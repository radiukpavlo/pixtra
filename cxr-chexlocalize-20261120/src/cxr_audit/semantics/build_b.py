"""PadChest reference construction from the normalized ledger (SPEC 6 and 7).

This pure kernel does not open sources or decide release bindings. The S01 adapter
must verify them first. Synthetic records are exclusively acceptance controls.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from cxr_audit.provenance.status import write_blocked, write_json_atomic
from cxr_audit.semantics import assertions as _assertions
from cxr_audit.semantics.assertions import core_endpoint, resolve_union
from cxr_audit.semantics.geometry import (
    MaskPolicy,
    geometry,
    load_mask_policy,
    mask_geometry,
    mask_shape_qc,
    orientation_check,
)
from cxr_audit.semantics.registry import allowed_evidence, load_registry

REGISTRY_NAMES = tuple(f["name"] for f in load_registry()["features"])
CORE = _assertions.CORE
NEGATIVE_TIERS = _assertions.NEGATIVE_TIERS
resolve_assertion = _assertions.resolve_assertion
DEVICES = ("device_electrical", "device_central_venous_catheter", "device_endotracheal_tube", "device_nsg_tube")


def extract(record: Mapping[str, Any], *, mask_policy: MaskPolicy | None = None,
            registry: dict[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    registry = load_registry() if registry is None else registry
    mask_policy = mask_policy or load_mask_policy()
    meta = record["meta"]
    if meta["dataset"] != "padchest_gr":
        raise ValueError("This kernel implements the PadChest contract only")
    features = {f["name"]: f for f in registry["features"]}
    supported = set(record["supported_features"])
    if supported - features.keys() or not isinstance(record["inventory_complete"], bool):
        raise ValueError("Invalid normalized inventory contract")
    if any(not allowed_evidence(features[n], meta["dataset"]) for n in supported):
        raise ValueError("Supported feature contradicts cohort evidence sources")
    findings = list(record["findings"])
    if len({f["finding_id"] for f in findings}) != len(findings):
        raise ValueError("Repeated finding identifier")
    row = {key: meta.get(key) for key in registry["metadata_columns"]}
    provenance: dict[str, Any] = {}
    def put(name: str, value: Any, state: str, tier: str | None, ids: Sequence[str] = ()) -> None:
        if state not in registry["states"] or (state == "OBSERVED" and value is None):
            raise ValueError("Invalid semantic state/value")
        if name not in supported:
            value, state, tier = None, "UNSUPPORTED", "E5_UNSUPPORTED"
        if tier not in {None, "E5_UNSUPPORTED"} and tier not in allowed_evidence(features[name], meta["dataset"]):
            raise ValueError("Evidence tier is disallowed for this feature and cohort")
        if state == "OBSERVED" and tier not in allowed_evidence(features[name], meta["dataset"]):
            raise ValueError("Observed cell lacks admitted evidence")
        row[f"{name}__value"] = value if state == "OBSERVED" else None
        row[f"{name}__state"] = state
        row[f"{name}__evidence"] = tier
        provenance[name] = {"state": state, "evidence_tier": tier, "finding_ids": sorted(set(ids)),
                            "source_refs": record["source_refs"], "annotation_locator": record["annotation_locator"],
                            "algorithm_id": features[name].get("algorithm_id"),
                            "upstream_reader_tier": "E1_EXISTING_READER" if tier in {"E3_BOX_GEOMETRY", "E3M_MASK_GEOMETRY"} and ids else None}
    for name, feature in features.items():
        unsupported = name not in supported or feature["family"] == "reserved_unsupported"
        put(name, None, "UNSUPPORTED" if unsupported else "NOT_MENTIONED", "E5_UNSUPPORTED" if unsupported else None)
    normal = record.get("negative_inventory_tier") == "E2N_NORMAL_STUDY"
    if normal and meta.get("source_class") != "Normal":
        raise ValueError("Normal-study tier lacks its source category")
    for name, feature in features.items():
        if feature["family"] != "finding_assertion" or name in {"opacity_core", "support_devices_any"} or name not in supported:
            continue
        tokens = set(feature.get("pcgr_tokens") or [])
        items = [f for f in findings if tokens.intersection(f["labels"])]
        if normal:
            items = [*items, {"finding_id": "normal-category", "assertion": "absent", "evidence_tier": "E2N_NORMAL_STUDY"}]
        if any(a["evidence_tier"] not in allowed_evidence(feature, meta["dataset"]) for a in items):
            raise ValueError("Assertion evidence tier is disallowed for this feature and cohort")
        value, state, tier, ids = resolve_assertion(items)
        put(name, value, state, tier, ids)
        provenance[name]["assertion_evidence_tiers"] = sorted({a["evidence_tier"] for a in items})
    def union(name: str, components: Sequence[str]) -> None:
        cells = [(row[f"{c}__value"], row[f"{c}__state"], row[f"{c}__evidence"], provenance[c]["finding_ids"])
                 for c in components]
        put(name, *resolve_union(cells))
    union("opacity_core", CORE)
    union("support_devices_any", DEVICES)
    core_tokens = {t for c in CORE for t in features[c]["pcgr_tokens"]}
    cf = [f for f in findings if f["assertion"] == "present" and core_tokens.intersection(f["labels"])]
    core_state = row["opacity_core__state"]
    value, state = core_endpoint(core_state, bool(cf), record["inventory_complete"])
    label = {"sample_id": meta["sample_id"], "endpoint": "Y_pcgr_core", "value": value, "state": state}
    ids = [f["finding_id"] for f in cf]
    locs = [set(f["location_tokens"]) | set(f.get("descriptor_tokens", [])) for f in cf]
    groups = {"side": ("core_left", "core_right"),
              "zone": ("core_zone_upper", "core_zone_middle", "core_zone_lower"),
              "lobe": ("core_lobe_rul", "core_lobe_rml", "core_lobe_rll", "core_lobe_lul", "core_lobe_lll")}
    for name, feature in features.items():
        if feature["family"] != "anatomy_location" or name not in supported:
            continue
        if value != 1:
            put(name, None, "NOT_APPLICABLE" if value == 0 else "UNCERTAIN", None, ids)
            continue
        if name in {"core_bilateral", "core_zone_count"}:
            continue
        tokens = set(feature.get("pcgr_location_tokens") or [])
        if not tokens:
            put(name, None, "UNSUPPORTED", "E5_UNSUPPORTED", ids)
            continue
        family = next((g for g in groups if name in groups[g]), None)
        if family or name == "core_zone_hilar":
            members = groups[family] if family else (*groups["zone"], *groups["lobe"], "core_zone_hilar")
            if family == "zone":
                members = (*members, *groups["lobe"])
            family_tokens = {t for n in members for t in features[n].get("pcgr_location_tokens", [])}
            complete = bool(locs) and all(location & family_tokens for location in locs)
        else:
            complete = any(location & tokens for location in locs)
        put(name, bool(any(location & tokens for location in locs)) if complete else None,
            "OBSERVED" if complete else "NOT_MENTIONED", "E2_REPORT_REVIEWED" if complete else None, ids)
    if value == 1:
        for name, members in (("core_bilateral", groups["side"]), ("core_zone_count", groups["zone"])):
            complete = all(row[f"{n}__state"] == "OBSERVED" for n in members)
            result = (all(row[f"{n}__value"] for n in members) if name == "core_bilateral"
                      else sum(row[f"{n}__value"] for n in members)) if complete else None
            put(name, result, "OBSERVED" if complete else "NOT_APPLICABLE" if name == "core_zone_count" else "NOT_MENTIONED",
                "E2_REPORT_REVIEWED" if complete else None, ids)
    rectangles = [b for f in cf for b in f["boxes"]]
    geometry_state = ("UNCERTAIN" if value is None or not record["inventory_complete"] else "NOT_LOCALIZABLE"
                      if any(f["localization_status"] != "complete" or not f["boxes"] for f in cf) else "OBSERVED")
    if any(f.get("box_set") != "official" for f in cf):
        raise ValueError("Primary geometry requires the official box set")
    geo = geometry(rectangles, meta["image_width"], meta["image_height"]) if geometry_state == "OBSERVED" else {}
    for name, feature in features.items():
        if feature["family"] == "box_geometry" and name in supported:
            result = geo.get(name)
            state = "NOT_APPLICABLE" if geometry_state == "OBSERVED" and result is None else geometry_state
            put(name, result, state, "E3_BOX_GEOMETRY" if state == "OBSERVED" else None, ids)
    mask = record.get("mask_record")
    row.update(mask_available=mask is not None, mask_qc_pass=False,
               mask_dice_rca_mean=None, mask_ctr_proxy=None)
    mask_ok = False
    mask_qc = {"passed": False, "reasons": ["MASK_MISSING"]}
    if mask is not None:
        dice = mask["dice_rca_mean"]
        row["mask_dice_rca_mean"] = dice
        row["mask_qc_pass"] = bool(np.isfinite(dice) and mask_policy.quality_threshold <= dice <= 1)
        mask_qc = {"passed": False, "reasons": []}
        if not row["mask_qc_pass"]:
            mask_qc["reasons"].append("MASK_QC_FAIL")
        elif (mask["height"], mask["width"]) != (meta["image_height"], meta["image_width"]):
            mask_qc["reasons"].append("MASK_DIMENSION_MISMATCH")
        elif not all(k in mask for k in ("left", "right", "heart")):
            mask_qc["reasons"].append(mask.get("qc_reason") or "MASK_ARRAYS_MISSING")
        else:
            mask_qc = mask_shape_qc(mask["left"], mask["right"], meta["image_width"], meta["image_height"])
            side_ok = mask["side_check"] == "passed" and orientation_check(
                left_lung=mask["left"], right_lung=mask["right"], heart=mask["heart"]) == "passed"
            mask_qc["orientation_verified"] = side_ok
            if not side_ok:
                mask_qc["reasons"].append("MASK_ORIENTATION_UNVERIFIED")
            mask_ok = not mask_qc["reasons"]
            mask_qc["passed"] = mask_ok
    mask_values = {}
    if mask_ok:
        try:
            mask_values = mask_geometry(rectangles if geometry_state == "OBSERVED" else [],
                                        left_lung=mask["left"], right_lung=mask["right"],
                                        width=meta["image_width"], height=meta["image_height"], policy=mask_policy)
        except ValueError:
            mask_ok = False
            mask_qc.update(passed=False, reasons=[*mask_qc["reasons"], "MASK_ZONE_INVALID"])
        if mask_ok:
            def span(array: np.ndarray) -> int:
                widths = [int(columns[-1] - columns[0] + 1) for row in array
                          if (columns := np.flatnonzero(row)).size]
                return max(widths)
            # Explicit implementation reading, pending A7; not a clinical CTR.
            row["mask_ctr_proxy"] = span(mask["heart"]) / span(mask["left"] | mask["right"])
    for name, feature in features.items():
        if feature["family"] != "mask_geometry" or name not in supported:
            continue
        state = ("QC_BLOCKED" if not mask_ok else geometry_state
                 if name != "mask_lung_area_fraction" and geometry_state != "OBSERVED" else "OBSERVED")
        put(name, mask_values.get(name), state, "E3M_MASK_GEOMETRY" if state == "OBSERVED" else None, ids)
        provenance[name]["mask_qc"] = mask_qc
    if not all(meta.get(key) is True for key in ("qc_decode_ok", "qc_finite", "qc_nonconstant")):
        for name in features:
            if row[f"{name}__state"] != "UNSUPPORTED":
                put(name, None, "QC_BLOCKED", None, provenance[name]["finding_ids"])
        label.update(value=None, state="QC_BLOCKED")
    for name in registry["metadata_columns"]:
        provenance[name] = {"source_refs": record["source_refs"], "annotation_locator": record["annotation_locator"]}
    provenance["mask_available"]["mask_qc"] = mask_qc
    return row, provenance, label


def synthetic_record(**flags: bool) -> dict[str, Any]:
    registry = load_registry()
    features = {f["name"]: f for f in registry["features"]}
    record: dict[str, Any] = {
        "synthetic": True, "meta": {"sample_id": "synthetic:one", "dataset": "padchest_gr",
        "dataset_version": "synthetic", "patient_id": "synthetic:p1", "study_id": "one", "image_id": "one",
        "split": "train", "projection": "PA", "image_width": 100, "image_height": 100,
        "qc_decode_ok": True, "qc_finite": True, "qc_nonconstant": True, "source_class": None},
        "inventory_complete": True, "supported_features": [f["name"] for f in features.values()
            if allowed_evidence(f, "padchest_gr") and f["family"] != "reserved_unsupported" and (f["family"] != "finding_assertion" or f.get("pcgr_tokens")
            or f["name"] in {"opacity_core", "support_devices_any"})],
        "source_refs": [], "annotation_locator": "synthetic", "findings": [], "mask_record": None}
    if flags.get("negative_category"):
        record["negative_inventory_tier"] = "E2N_NORMAL_STUDY"
        record["meta"]["source_class"] = "Normal"
    if flags.get("core_positive_unboxed") or flags.get("core_conflict"):
        record["findings"].append({"finding_id": "f1", "assertion": "present",
            "labels": features["consolidation"]["pcgr_tokens"], "location_tokens": [], "descriptor_tokens": [],
            "evidence_tier": "E2_REPORT_REVIEWED", "localization_status": "unlocalized", "boxes": [], "box_set": "official"})
    if flags.get("core_conflict"):
        record["findings"].append({**record["findings"][0], "finding_id": "f2", "assertion": "absent", "evidence_tier": "E2L_REPORT_LLM"})
    return record


def write_schemas(out_dir: str | Path) -> None:
    root = Path(out_dir)
    if list(root.glob("B_*.parquet")):
        raise FileExistsError("Schema-only destination contains data-bearing artifacts")
    registry = load_registry()
    fields = dict(registry["metadata_columns"])
    for feature in registry["features"]:
        fields.update({f"{feature['name']}__value": {"dtype": feature["dtype"], "nullable": True},
                       f"{feature['name']}__state": {"enum": registry["states"]},
                       f"{feature['name']}__evidence": {"enum": list(registry["evidence_tiers"]), "nullable": True}})
    write_json_atomic(root / "B_padchest_gr.schema.json", {"version": "4.0.0", "fields": fields})
    write_json_atomic(root / "semantic_registry.json", registry)
    (root / "B_padchest_gr.preview.csv").write_text(",".join(fields) + "\n", encoding="utf-8")
    write_blocked(root, "BLOCKED_DATA_ACCESS", ["verified_normalized_padchest_ledger"],
                  produced=["schemas", "registry", "header_only_preview"], not_produced=["B_padchest_gr.parquet"])


def self_test() -> None:
    if len(REGISTRY_NAMES) != 75:
        raise AssertionError("Registry count")
    for flags in ({"negative_category": True}, {"core_positive_unboxed": True}, {"core_conflict": True}):
        row, provenance, _label = extract(synthetic_record(**flags))
        if len(row) != 248 or len(provenance) != 248 - 2 * 75:
            raise AssertionError("Schema or provenance count")
        for name in REGISTRY_NAMES:
            if row[f"{name}__state"] != "OBSERVED" and row[f"{name}__value"] is not None:
                raise AssertionError("Non-observed value")
