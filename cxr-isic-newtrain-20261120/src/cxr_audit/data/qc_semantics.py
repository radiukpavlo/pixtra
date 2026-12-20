"""Captured S01 QC mechanics; no original-release authentication or admission."""
from __future__ import annotations

import hashlib
import io
import math

import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from PIL import Image

from cxr_audit.data.chexmask import DECODER_COMMIT, DECODER_FORMAT
from cxr_audit.data.mask_diagnostics import mask_record_schema, summarize_masks
from cxr_audit.data.qc_capture import CapturedQCInputs, _require, _strict_json
from cxr_audit.data.qc_panels import MANUAL_SCHEMA, TRIAGE_SCHEMA, select_panels, triage
from cxr_audit.data.qc_verification import QCInspectionError, verify_qc_ledgers
from cxr_audit.provenance import acceptance_components as ac
from cxr_audit.provenance.hashing import is_sha256, sha256_json


def _same(left, right):
    return sha256_json(left) == sha256_json(right)


def _yaml(raw):
    class Loader(yaml.SafeLoader):
        pass

    def mapping(loader, node):
        # Preserve standard YAML merge/anchor semantics used by the frozen registry,
        # while refusing duplicate explicitly written keys (including nested maps).
        keys = []
        merges = 0
        for key_node, _ in node.value:
            if key_node.tag == "tag:yaml.org,2002:merge":
                merges += 1
            else:
                key = loader.construct_object(key_node, deep=True)
                _require(key not in keys)
                keys.append(key)
        _require(merges <= 1)
        loader.flatten_mapping(node)
        return yaml.SafeLoader.construct_mapping(loader, node, deep=True)

    Loader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, mapping)
    return yaml.load(raw, Loader=Loader)


def _table(captured, name, schema=None):
    table = pq.ParquetFile(pa.BufferReader(captured.files[name])).read(use_pandas_metadata=False)
    if schema is not None:
        _require(table.schema.equals(schema, check_metadata=True))
    return table.to_pylist()


def _mask_binding_limits(captured):
    sources = captured.manifest["publication_identity"].get("configuration_sources")
    if type(sources) is not dict:
        raise QCInspectionError("S01 configuration-source inventory is invalid")
    name = "configs/source_bindings/chexmask.json"
    if name not in sources:
        return ["mask_binding_bytes_not_build_bound", "mask_binding_build_pin_absent"]
    if not is_sha256(sources[name]):
        raise QCInspectionError("CheXmask build pin is malformed")
    if hashlib.sha256(captured.policy_bytes["mask_binding"]).hexdigest() != sources[name]:
        raise QCInspectionError("CheXmask binding bytes differ from the S01 build pin")
    return []


def _policy(captured):
    config = _strict_json(captured.files["B_padchest_gr.config.json"])
    cohorts = _yaml(captured.policy_bytes["cohorts"])
    registry = _yaml(captured.policy_bytes["registry"])
    binding = _strict_json(captured.policy_bytes["mask_binding"])
    identity = captured.manifest["publication_identity"]
    for name, source in (("cohorts", "configs/cohorts.yaml"), ("registry", "registry/semantic_registry.yaml")):
        _require(hashlib.sha256(captured.policy_bytes[name]).hexdigest() == identity["configuration_sources"][source])
    policy = {name: cohorts[name] for name in ("qc_panels", "qc_severity")}
    _require(sha256_json(policy) == identity["qc_policy_sha256"])
    _require(sha256_json(registry) == config["registry_sha256"] == captured.manifest["registry_sha256"])
    mask_policy = {k: cohorts["chexmask"][k] for k in ("quality_threshold", "zone_threshold", "side_threshold")}
    _require(all(type(v) in {float, int} and math.isfinite(v) for v in mask_policy.values()))
    _require(_same(mask_policy, config["mask_policy"]) and sha256_json(mask_policy)
             == config["mask_policy_sha256"] == captured.manifest["mask_policy_sha256"] == identity["mask_policy_sha256"])
    _require(binding["quality"]["threshold"] == mask_policy["quality_threshold"] == 0.70)
    # Current triage's numeric interpretation must agree with the bound policy tokens.
    _require(cohorts["qc_severity"]["high"] == ["mask_missing", "mask_qc_fail", "lung_area_fraction_lt_0.05",
                                               "lung_area_fraction_gt_0.70", "lung_asymmetry_gt_0.60"])
    return policy, mask_policy, registry, config



def _source_binding(captured):
    node = next(n for n in captured.graph["artifacts"] if n["role"] == "s01_source_binding")
    return _strict_json(captured.snapshot.capture(node["path"], digest=node["sha256"], size=node["bytes"], decode=True))


def _panels(captured, manual, b_rows, records, binding):
    by_b = {r["sample_id"]: r for r in b_rows}
    by_record = {r["meta"]["sample_id"]: r for r in records}
    expected_files = set()
    rendered = 0
    for row in manual:
        if row["panel_status"] != "RENDERED":
            continue
        name = "qc/" + row["panel_path"]
        receipt_name = name.removesuffix(".png") + ".json"
        expected_files.update((name, receipt_name))
        _require(captured.manifest["files"].get(name) == row["panel_sha256"]
                 and captured.manifest["files"].get(receipt_name) == row["panel_receipt_sha256"])
        image_raw = captured.snapshot.capture(captured.candidate_root / name, digest=row["panel_sha256"], decode=True)
        receipt_raw = captured.snapshot.capture(captured.candidate_root / receipt_name,
                                                digest=row["panel_receipt_sha256"], decode=True)
        with Image.open(io.BytesIO(image_raw)) as image:
            _require(image.format == "PNG" and image.size == (2000, 1200) and getattr(image, "n_frames", 1) == 1)
            image.verify()
        receipt = _strict_json(receipt_raw)
        _require(set(receipt) == {"schema", "class", "scope", "triage", "image_source", "mask_source", "source_refs",
                 "registry_values", "native_official_boxes", "mask_display_status", "decoder_commit", "decoder_format",
                 "display", "panel_sha256", "adjudication"})
        _require(receipt["schema"] == "cxr_audit.qc_panel/1" and receipt["class"] == "restricted"
                 and receipt["scope"] == "padchest_gr/train" and receipt["adjudication"] == "pending_review"
                 and receipt["panel_sha256"] == row["panel_sha256"]
                 and receipt["decoder_commit"] == DECODER_COMMIT and receipt["decoder_format"] == DECODER_FORMAT)
        _require(_same(receipt["triage"], {k: row[k] for k in TRIAGE_SCHEMA.names}))
        display = receipt["display"]
        _require(set(display) == {"normalization", "vmin", "vmax", "inversion_applied", "mask_resampling", "native_pixel_edges"}
                 and display["normalization"] == "linear native bit depth" and type(display["vmin"]) is int
                 and display["vmin"] == 0 and display["vmax"] in {255, 65535, None}
                 and display["inversion_applied"] is False and display["mask_resampling"] is False
                 and display["native_pixel_edges"] is True)
        _require(receipt["mask_display_status"] in {"missing", "not_available", "dimension_mismatch_no_overlay",
                                                   "invalid_rle_no_overlay", "display_only_not_quality_approval"})
        source = receipt["image_source"]
        _require(type(source) is dict and set(source) == {"path", "sha256", "bytes"}
                 and type(source["path"]) is str and is_sha256(source["sha256"])
                 and type(source["bytes"]) is int and source["bytes"] > 0)
        _require(_same(receipt["mask_source"], binding["runtime"].get("mask_source")))
        sid = row["sample_id"]
        if sid in by_record:
            record = by_record[sid]
            boxes = sorted({tuple(box) for finding in record["findings"] for box in finding["boxes"]})
            _require(_same(receipt["registry_values"], by_b[sid])
                     and _same(receipt["source_refs"], record["source_refs"])
                     and _same(receipt["native_official_boxes"], boxes)
                     and {**source, "role": "image"} in record["source_refs"])
        else:
            _require(row["reasons"] == ["decode_failure"] and receipt["registry_values"] == {}
                     and receipt["native_official_boxes"] == [])
        rendered += 1
    _require({n for n in captured.manifest["files"] if n.startswith("qc/panels/")} == expected_files)
    return rendered


def _s02_dispositions(captured, records):
    units = [n for n in captured.graph["artifacts"] if n["role"] == "s02_unit"]
    if not units:
        return None
    # The complete source/identity/execution/manifest graph was verified first.
    _require(any(n["role"] == "s02_manifest" for n in captured.graph["artifacts"]))
    excluded = {}
    for node in units:
        receipt = _strict_json(captured.snapshot.capture(node["path"], digest=node["sha256"], size=node["bytes"], decode=True))
        for row in receipt["excluded"]:
            _require(row["sample_id"] not in excluded)
            excluded[row["sample_id"]] = row
    required = 0
    for index, record in enumerate(records):
        meta = record["meta"]
        reason = "nonfinite_intensity" if not meta["qc_finite"] else "zero_percentile_span" if not meta["qc_nonconstant"] else None
        if reason is not None:
            _require(excluded.get(meta["sample_id"]) == {"sample_id": meta["sample_id"], "source_row": index, "reason": reason})
            required += 1
    return required

def verify_captured_qc(captured: CapturedQCInputs) -> dict:
    """Verify supplied row mechanics, retaining every original acceptance hold.

    This verifies panel-file integrity, not visual correctness against original
    clinical pixels, source truth or excluded-identity joins. It publishes no receipt.
    """
    try:
        captured.verify_unchanged()
        nodes, order = ac._nodes(captured.graph)
        ac._component_checks(nodes, order, captured.graph["source_s01_manifest_sha256"], captured.snapshot)
        mask_binding_limits = _mask_binding_limits(captured)
        policy, mask_policy, registry, config = _policy(captured)
        binding = _source_binding(captured)
        ledger = _table(captured, "qc/triage.parquet", TRIAGE_SCHEMA)
        manual = _table(captured, "qc/manual_review.parquet", MANUAL_SCHEMA)
        summary = _strict_json(captured.files["qc/summary.json"])
        counts = verify_qc_ledgers(ledger, manual, summary, policy)
        b_rows = _table(captured, "train/B_padchest_gr.parquet")
        y_rows = _table(captured, "train/Y_padchest_gr.parquet")
        masks = _table(captured, "chexmask/mask_records_padchest_gr.parquet", mask_record_schema())
        records = [_strict_json(line) for line in captured.files["normalized_padchest_gr_train.jsonl"].splitlines()]
        ids = [r["sample_id"] for r in b_rows]
        _require(ids == sorted(set(ids)) and len(ids) == captured.manifest["included"])
        _require([r["sample_id"] for r in y_rows] == ids == [r["sample_id"] for r in masks]
                 and [r["meta"]["sample_id"] for r in records] == ids)
        by_id = {r["sample_id"]: r for r in ledger}
        lineages = {}
        provenance = pq.ParquetFile(pa.BufferReader(captured.files["B_padchest_gr.provenance.parquet"]))
        pairs = set()
        for batch in provenance.iter_batches(columns=["sample_id", "feature", "lineage_json"]):
            for sid, feature, raw in zip(*(batch.column(name).to_pylist() for name in
                                         ("sample_id", "feature", "lineage_json")), strict=True):
                pair = sid, feature
                _require(pair not in pairs)
                pairs.add(pair)
                if feature == "mask_available":
                    lineages[pair] = _strict_json(raw.encode("utf-8"))
        features = {f["name"]: f for f in registry["features"]}
        supported = set(config["supported_features"])
        mask_features = [name for name, spec in features.items() if name in supported and spec["family"] == "mask_geometry"]
        expected = []
        for record, b_row, y_row, mask in zip(records, b_rows, y_rows, masks, strict=True):
            sid = b_row["sample_id"]
            meta = record["meta"]
            qc = lineages[sid, "mask_available"]["mask_qc"]
            expected.append(triage(meta, qc))
            _require(sid in by_id)
            technical = all(meta[k] for k in ("qc_decode_ok", "qc_finite", "qc_nonconstant"))
            _require(mask["technical_qc_pass"] is technical and by_id[sid]["technical_qc_pass"] is technical)
            _require(mask["geometry_qc_pass"] is bool(qc["passed"])
                     and mask["image_orientation_verified"] is meta["qc_orientation_verified"]
                     and mask["mask_qc_pass"] is b_row["mask_qc_pass"])
            dice = b_row["mask_dice_rca_mean"]
            quality = dice is not None and math.isfinite(dice) and mask_policy["quality_threshold"] <= dice <= 1
            _require(b_row["mask_qc_pass"] is quality and mask["dice_rca_mean"] == dice)
            observed = sum(b_row[name + "__state"] == "OBSERVED" and b_row[name + "__evidence"] == "E3M_MASK_GEOMETRY"
                           for name in mask_features)
            _require(mask["observed_e3m_cells"] == observed)
            allowed = quality and meta["qc_orientation_verified"] and qc["passed"] and technical
            if observed:
                _require(bool(allowed) and qc.get("orientation_verified") is True)
            for name in mask_features:
                state, evidence = b_row[name + "__state"], b_row[name + "__evidence"]
                if not allowed:
                    _require(state == "QC_BLOCKED" and evidence is None)
                if state == "QC_BLOCKED":
                    _require(not technical or by_id[sid]["severity_level"] >= 3)
            if not technical:
                _require(all(b_row[name + "__state"] in {"QC_BLOCKED", "UNSUPPORTED"} for name in features))
                _require(all(y_row[name + "__state"] == "QC_BLOCKED" for name in captured.manifest["head_order"]))
        excluded = _table(captured, "cohort_exclusions.parquet", pa.schema([("source_locator", pa.string()), ("reason", pa.string())]))
        _require(all(r["reason"] == "DECODE_FAILURE" for r in excluded))
        decode = [r for r in ledger if r["reasons"] == ["decode_failure"]]
        _require(len(decode) == len(excluded) == captured.manifest["excluded"]
                 and not set(ids).intersection(r["sample_id"] for r in decode))
        # Decode observations cannot be joined to locators from published columns alone.
        expected.extend({k: row[k] for k in TRIAGE_SCHEMA.names if k not in
                         {"random_selected", "mandatory_selected", "selected", "selection_rank_sha256"}} for row in decode)
        _require(_same(select_panels(expected, policy), ledger))
        mask_source = binding["runtime"].get("mask_source")
        for mask in masks:
            _require(mask["source_sha256"] == (mask_source["sha256"] if mask_source is not None else None))
            _require(mask["decoder_commit"] == (DECODER_COMMIT if mask_source is not None else None)
                     and mask["decoder_format"] == (DECODER_FORMAT if mask_source is not None else None))
        counts["actual_rendered_panels_verified"] = _panels(captured, manual, b_rows, records, binding)
        s02_required = _s02_dispositions(captured, records)
        counts["S02_required_technical_exclusions_verified"] = s02_required
        diagnostics = summarize_masks(masks)
        _require(_same(diagnostics, _strict_json(captured.files["mask_diagnostics.json"]))
                 and _same(diagnostics, captured.manifest["mask_diagnostics"]))
        _require(type(captured.manifest["pending_checks"]) is list)
        captured.verify_unchanged()
        return {"counts": counts, "pending_checks": list(captured.manifest["pending_checks"]),
                "original_source_authenticated": False, "computational_QC_verified": False,
                "manual_adjudication_performed": False, "analysis_eligible": False,
                "remaining": (["unrendered_selected_panels"] if counts["rendered"] < counts["selected"] else [])
                + (["actual_S02_technical_exclusions"] if s02_required is None else [])
                + ["excluded_source_locator_identity_join", "original_source_authentication",
                              "pending_A7_mask_readings"] + mask_binding_limits}
    except QCInspectionError:
        raise
    except (PermissionError, OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError, yaml.YAMLError, Image.DecompressionBombError):
        raise QCInspectionError("Captured QC mechanics differ; preserve evidence") from None
