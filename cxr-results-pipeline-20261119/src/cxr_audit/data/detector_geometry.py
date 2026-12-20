"""Pure inspection of the existing S01 native reference geometry, never S09 admission.

All arguments are already captured bytes from a guarded caller. No path, source
reference, annotation locator, image or mask is opened here. The complete normalized
finding inventory is the inspection reference, not the subset named by B lineage.
This does not authenticate that ledger against original annotations, change Y,
transform coordinates, publish a receipt or establish detector eligibility on the
transport. Those acceptance steps remain unavailable.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Mapping
from typing import Any

from cxr_audit.provenance.hashing import is_sha256, sha256_json

FRAME = "native_xyxy_pixel_edges"
REFERENCE = "train/reference_geometry_padchest_gr.parquet"
NORMALIZED = "normalized_padchest_gr_train.jsonl"
CONFIG = "B_padchest_gr.config.json"
B_SCHEMA = "B_padchest_gr.schema.json"
B_TABLE = "train/B_padchest_gr.parquet"
Y_TABLE = "train/Y_padchest_gr.parquet"
LINEAGE = "B_padchest_gr.provenance.parquet"
PAYLOADS = frozenset({CONFIG, B_SCHEMA, NORMALIZED, B_TABLE, Y_TABLE, LINEAGE, REFERENCE})
QC_FIELDS = ("qc_decode_ok", "qc_finite", "qc_nonconstant")


class DetectorGeometryError(PermissionError):
    """Captured source-side geometry is incomplete or inconsistent; disclose no rows."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise DetectorGeometryError(message)


def _same(actual: Any, expected: Any) -> bool:
    return sha256_json(actual) == sha256_json(expected)


def _object(pairs):
    value = {}
    for key, item in pairs:
        _require(key not in value, "Captured geometry JSON contains repeated fields")
        value[key] = item
    return value


def _nonfinite(_):
    raise DetectorGeometryError("Captured geometry JSON contains a nonfinite value")


def _float(value):
    number = float(value)
    _require(math.isfinite(number), "Captured geometry JSON contains a nonfinite value")
    return number


def _json(raw):
    return json.loads(raw, object_pairs_hook=_object, parse_constant=_nonfinite, parse_float=_float)


def _bytes(raw):
    _require(type(raw) is bytes, "Geometry inspection requires captured immutable bytes")
    return raw


def _sha(raw):
    return hashlib.sha256(_bytes(raw)).hexdigest()


def _boxes(raw, width, height):
    _require(isinstance(raw, list), "Official geometry needs an explicit box inventory")
    boxes = []
    for box in raw:
        _require(isinstance(box, list) and len(box) == 4
                 and all(type(v) in (int, float) and math.isfinite(v) for v in box),
                 "Official geometry contains a malformed or nonfinite rectangle")
        x0, y0, x1, y1 = box
        _require(0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height,
                 "Official geometry contains a degenerate or out-of-frame rectangle")
        # Native float64 only: no float32 conversion, rounding, clipping or transform.
        boxes.append(tuple(float(v) for v in box))
    return sorted(set(boxes))


def _reference_schema():
    import pyarrow as pa

    return pa.schema([
        pa.field("sample_id", pa.string(), nullable=False),
        pa.field("patient_id", pa.string(), nullable=False),
        pa.field("image_width", pa.int32(), nullable=False),
        pa.field("image_height", pa.int32(), nullable=False),
        pa.field("coordinate_frame", pa.string(), nullable=False),
        pa.field("box_state", pa.string(), nullable=False),
        pa.field("official_boxes", pa.list_(pa.field("element", pa.list_(pa.field("element", pa.float64()), 4)))),
    ])


def _bound_inputs(manifest_raw, config_raw, registry_raw, binding_raw, classifier_raw):
    """Check captured binding/configuration identities before any Parquet allocation."""
    import yaml

    from cxr_audit.data.padchest_gr import source_core_tokens

    manifest = _json(_bytes(manifest_raw))
    _require(isinstance(manifest, dict) and manifest.get("schema") == "cxr_audit.s01_B_contract/2"
             and manifest.get("stage") == "S01" and manifest.get("scope") == "train_only"
             and manifest.get("status") == "BUILT_NOT_YET_ANALYSIS_ELIGIBLE"
             and manifest.get("heads_status") == "CANDIDATE_NOT_FROZEN",
             "Geometry inspection requires the existing unpromoted training-only S01 candidate")
    _require(isinstance(manifest.get("files"), dict)
             and is_sha256(manifest["files"].get(CONFIG)) and _sha(config_raw) == manifest["files"][CONFIG],
             "Captured geometry configuration differs from its pinned file hash")
    identity = manifest.get("publication_identity")
    _require(isinstance(identity, dict)
             and _same(sha256_json(identity), manifest.get("publication_identity_sha256")),
             "S01 publication identity is not hash-bound")
    sources = identity.get("configuration_sources")
    _require(isinstance(sources, dict)
             and _sha(registry_raw) == sources.get("registry/semantic_registry.yaml")
             and _sha(classifier_raw) == sources.get("configs/base_model/classifier.yaml"),
             "Captured geometry configuration differs from S01 consumed bytes")
    config = _json(config_raw)
    _require(isinstance(config, dict) and _sha(binding_raw) == config.get("bindings_sha256")
             and config.get("bindings_sha256") == identity.get("source_binding_sha256"),
             "Captured source binding differs from the S01 configuration and identity")
    registry, classifier, binding = yaml.safe_load(registry_raw), yaml.safe_load(classifier_raw), _json(binding_raw)
    _require(isinstance(binding, dict) and binding.get("status") == "frozen"
             and binding.get("cohort") == "padchest_gr" and isinstance(binding.get("runtime"), dict),
             "A frozen source-side core vocabulary binding is required")
    _require(identity.get("source_binding_content_sha256") == sha256_json(binding),
             "Captured source binding content differs from its S01 publication identity")
    runtime = binding["runtime"]
    contract = runtime.get("training_source_contract")
    _require(isinstance(contract, dict) and contract.get("schema") == "cxr_audit.padchest_training_sources/1"
             and contract.get("scope") == "train_only"
             and runtime.get("box_frame") == "normalized_xyxy_pixel_edges"
             and runtime.get("dataset_version") == config.get("dataset_version")
             and _same(runtime.get("supported_features"), config.get("supported_features")),
             "Source geometry scope, frame, version or supported-feature binding differs")
    _require(manifest.get("training_source_contract_sha256") == sha256_json(contract),
             "Captured training source contract differs from its S01 manifest hash")
    try:
        tokens = source_core_tokens(binding, registry["features"])
    except (PermissionError, KeyError, TypeError):
        raise DetectorGeometryError("Source core vocabulary binding is unavailable or differs from the captured registry") from None
    policy = {"min_positive_train_studies": classifier["heads"]["min_positive_train_studies"]}
    policy_hash = sha256_json(policy)
    _require(_same(config.get("head_selection_policy"), policy)
             and config.get("head_selection_policy_sha256") == policy_hash
             and identity.get("head_policy_sha256") == policy_hash,
             "S01 consumed head policy differs between captured configuration and publication identity")
    return manifest, config, registry, tokens, policy


def verify_geometry_binding(manifest_raw: bytes, config_raw: bytes, *, registry_raw: bytes,
                            binding_raw: bytes, classifier_raw: bytes) -> None:
    """Preflight captured optional graph binding metadata; no I/O or authenticity claim."""
    try:
        _bound_inputs(manifest_raw, config_raw, registry_raw, binding_raw, classifier_raw)
    except DetectorGeometryError:
        raise
    except Exception:  # noqa: BLE001 - Public boundary must redact all captured parser/helper failures.
        raise DetectorGeometryError("Captured geometry binding metadata is malformed or inconsistent") from None


def _core_reference(record, registry, has_present):
    """Recompute bound normalized core semantics; never authenticate raw annotations."""
    from cxr_audit.semantics.assertions import (
        CORE,
        core_endpoint,
        resolve_assertion,
        resolve_union,
    )
    from cxr_audit.semantics.registry import allowed_evidence

    features = {feature["name"]: feature for feature in registry["features"]}
    supported = set(record["supported_features"])
    normal = record.get("negative_inventory_tier") == "E2N_NORMAL_STUDY"
    _require(not normal or record["meta"].get("source_class") == "Normal",
             "Normal-study evidence contradicts its normalized source category")
    cells = {}
    for name in CORE:
        if name not in supported:
            cells[name] = (None, "UNSUPPORTED", "E5_UNSUPPORTED", [])
            continue
        tokens = set(features[name].get("pcgr_tokens") or [])
        items = [finding for finding in record["findings"] if tokens.intersection(finding["labels"])]
        if normal:
            items = [*items, {"finding_id": "normal-category", "assertion": "absent", "evidence_tier": "E2N_NORMAL_STUDY"}]
        _require(all(item["evidence_tier"] in allowed_evidence(features[name], record["meta"]["dataset"])
                     for item in items), "Core assertion evidence is not admitted by the bound registry")
        cells[name] = resolve_assertion(items)
    cells["opacity_core"] = resolve_union([cells[name] for name in CORE])
    value, state = core_endpoint(cells["opacity_core"][1], has_present, record["inventory_complete"])
    if not all(record["meta"][field] for field in QC_FIELDS):
        for name, cell in cells.items():
            if cell[1] != "UNSUPPORTED":
                cells[name] = (None, "QC_BLOCKED", None, cell[3])
        value, state = None, "QC_BLOCKED"
    return cells, value, state


def _verify(manifest_raw, payloads, registry_raw, binding_raw, classifier_raw):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from cxr_audit.data.head_support import verify_training_head_support
    from cxr_audit.data.s01_inventory import verify_s01_inventory
    from cxr_audit.semantics.geometry import geometry

    _require(isinstance(payloads, Mapping) and set(payloads) == PAYLOADS,
             "Geometry inspection payload inventory differs")
    manifest, config, registry, tokens, policy = _bound_inputs(
        manifest_raw, payloads[CONFIG], registry_raw, binding_raw, classifier_raw)
    for name in sorted(PAYLOADS):
        digest = manifest["files"].get(name)
        _require(is_sha256(digest) and _sha(payloads[name]) == digest,
                 "A captured geometry component differs from its pinned file hash")
    records = [_json(line) for line in payloads[NORMALIZED].splitlines()]
    schema_document = _json(payloads[B_SCHEMA])

    def table(name):
        return pq.ParquetFile(pa.BufferReader(payloads[name])).read(use_pandas_metadata=False)

    labels, b_table, provenance, reference = (table(name) for name in (Y_TABLE, B_TABLE, LINEAGE, REFERENCE))
    verify_training_head_support(manifest, records, labels, expected_policy=policy)
    verify_s01_inventory(manifest, config, schema_document, records, b_table, provenance, registry=registry)
    reference_contract = {"file": REFERENCE, "class": "restricted", "coordinate_frame": FRAME,
                          "ordered_row_sha256": manifest["ordered_row_sha256"], "normalized_source": NORMALIZED,
                          "canvas_transform_status": "PENDING_S02"}
    _require(_same(manifest.get("reference_geometry"), reference_contract), "S01 reference geometry contract differs")
    entry = manifest["partition_files"]["train"].get(REFERENCE.removeprefix("train/"))
    _require(_same(entry, {"sha256": manifest["files"][REFERENCE], "rows": len(records),
                           "ordered_row_sha256": manifest["ordered_row_sha256"]}),
             "S01 reference geometry row/order/file identity differs")
    schema = _reference_schema()
    _require(reference.schema.equals(schema, check_metadata=True) and len(reference) == len(records),
             "Native reference geometry schema, metadata or row count differs")
    reference.validate(full=True)
    _require(all(field.nullable or reference[field.name].null_count == 0 for field in schema),
             "Native reference geometry contains a null required value")
    refs, b_rows, y_rows = reference.to_pylist(), b_table.to_pylist(), labels.to_pylist()
    _require([row["sample_id"] for row in refs] == [record["meta"]["sample_id"] for record in records],
             "Native reference geometry differs from the exact normalized row order")
    lineage = {(cell["sample_id"], cell["feature"]): _json(cell["lineage_json"]) for cell in provenance.to_pylist()}
    geometry_features = [feature["name"] for feature in registry["features"] if feature["family"] == "box_geometry"]
    _require("box_n" in geometry_features and {"box_n", "opacity_core"} <= set(config["supported_features"]),
             "Detector geometry requires supported core and box-count references")
    counts = Counter()
    for record, row, label, ref in zip(records, b_rows, y_rows, refs, strict=True):
        meta = record["meta"]
        width, height = meta["image_width"], meta["image_height"]
        _require(all(type(v) is int and 0 < v <= 2**31 - 1 for v in (width, height))
                 and meta.get("qc_orientation_verified") is True
                 and type(record.get("inventory_complete")) is bool,
                 "Native source dimensions, orientation or inventory completeness is unverified")
        _require(_same([ref[k] for k in ("patient_id", "image_width", "image_height", "coordinate_frame")],
                       [meta["patient_id"], width, height, FRAME]), "Reference frame, dimensions or patient join differs")
        core, rectangles = [], []
        for finding in record["findings"]:
            _require(finding.get("assertion") in {"present", "absent", "uncertain"}
                     and isinstance(finding.get("labels"), list)
                     and all(isinstance(token, str) and token for token in finding["labels"]),
                     "Normalized finding assertion or token inventory is malformed")
            matched = tokens.intersection(finding["labels"])
            if finding["assertion"] != "present" or not matched:
                continue
            _require(finding.get("box_set") == "official", "Core finding geometry is not the official box set")
            boxes = _boxes(finding.get("boxes"), width, height)
            status = finding.get("localization_status")
            _require((status == "complete" and bool(boxes)) or (status == "unlocalized" and not boxes),
                     "Core finding localization status contradicts its official boxes")
            core.append(finding)
            rectangles.extend(boxes)
        ids = sorted(finding["finding_id"] for finding in core)
        y, y_state = label["Y_pcgr_core"], label["Y_pcgr_core__state"]
        semantic, expected_y, expected_y_state = _core_reference(record, registry, bool(core))
        _require(_same([y, y_state], [expected_y, expected_y_state]),
                 "Core endpoint state/value contradicts the complete present-core inventory and normalized assertions")
        for name, expected in semantic.items():
            _require(_same([row[name + suffix] for suffix in ("__value", "__state", "__evidence")], list(expected[:3])),
                     "Core semantic state/value contradicts the bound normalized assertions")
        state = ("QC_BLOCKED" if not all(meta[field] for field in QC_FIELDS) else
                 "UNCERTAIN" if y is None or not record["inventory_complete"] else
                 "NOT_LOCALIZABLE" if any(finding["localization_status"] != "complete" for finding in core) else "OBSERVED")
        expected_boxes = [list(box) for box in sorted(set(rectangles))] if state == "OBSERVED" else None
        _require(ref["box_state"] == state and _same(ref["official_boxes"], expected_boxes),
                 "Native reference boxes/state omit or contradict the complete core finding inventory")
        values = geometry(expected_boxes, width, height) if state == "OBSERVED" else {}
        for name in geometry_features:
            if name not in record["supported_features"]:
                continue
            expected_state = "NOT_APPLICABLE" if state == "OBSERVED" and values.get(name) is None else state
            tier = "E3_BOX_GEOMETRY" if expected_state == "OBSERVED" else None
            _require(_same([row[name + suffix] for suffix in ("__value", "__state", "__evidence")],
                           [values.get(name), expected_state, tier])
                     and _same(lineage[(meta["sample_id"], name)]["finding_ids"], ids),
                     "B geometry or lineage omits or contradicts the complete core finding inventory")
        counts[state] += 1
        counts["present_core_findings"] += len(core)
        counts["official_boxes"] += len(expected_boxes or [])
    return {"rows": len(records), "source_manifest_sha256": _sha(manifest_raw), "geometry_counts": dict(sorted(counts.items())),
            "analysis_eligible": False, "real_input_admission": False, "upload_authorized": False,
            "historical_reference_authenticated": False, "component_producer_identity_authenticated": False,
            "manual_QC_verified": False, "S02_on_the_fly_acceptance_verified": False,
            "full_stage_provenance_verified": False, "transport_geometry_verified": False,
            "remaining_requirements": ["original_annotation_and_source_binding_authentication", "manual_QC_and_dispositions",
                                       "S02_native_to_canvas_transform_and_exclusion_binding",
                                       "receipt_backed_detector_transport_and_final_acceptance"]}


def verify_detector_geometry(manifest_raw: bytes, payloads: Mapping[str, bytes], *, registry_raw: bytes,
                             binding_raw: bytes, classifier_raw: bytes) -> dict[str, Any]:
    """Inspect captured source-side native geometry and return aggregate, unpromoted facts.

    The caller must guard/capture these exact input bytes and recheck them before
    publishing any inspection. Arbitrary host inputs and claimed source identities
    are not authenticated here. Missing source bindings refuse explicitly; the
    current final S01/S02/transport acceptance hold is not changed or satisfied.
    """
    try:
        return _verify(manifest_raw, payloads, _bytes(registry_raw), _bytes(binding_raw), _bytes(classifier_raw))
    except DetectorGeometryError:
        raise
    except Exception:  # noqa: BLE001 - Public boundary must redact all captured parser/helper failures.
        raise DetectorGeometryError("Captured source geometry or its bound inputs are malformed or inconsistent") from None
