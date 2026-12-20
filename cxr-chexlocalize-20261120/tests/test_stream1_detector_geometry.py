"""Source-side native detector geometry inspection, from actual synthetic S01 output."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image
from test_stream1_padchest_adapter import receipt
from test_stream1_padchest_adapter import release_fixture as source_release

from cxr_audit.config import repo_root
from cxr_audit.data.detector_geometry import (
    B_TABLE,
    CONFIG,
    LINEAGE,
    NORMALIZED,
    PAYLOADS,
    REFERENCE,
    Y_TABLE,
    DetectorGeometryError,
    verify_detector_geometry,
)
from cxr_audit.data.padchest_gr import load_release
from cxr_audit.data.padchest_tables import build_training_tables
from cxr_audit.provenance.hashing import sha256_json
from cxr_audit.semantics.geometry import geometry

release_fixture = source_release


def encoded(document):
    return (json.dumps(document, sort_keys=True, indent=2) + "\n").encode("utf-8")


def refresh(data):
    import hashlib

    manifest = json.loads(data["manifest_raw"])
    for name, raw in data["payloads"].items():
        digest = hashlib.sha256(raw).hexdigest()
        manifest["files"][name] = digest
        if name.startswith("train/"):
            manifest["partition_files"]["train"][name.removeprefix("train/")]["sha256"] = digest
    data["manifest_raw"] = encoded(manifest)


def captured(root, binding):
    return {"manifest_raw": (root / "B_padchest_gr.manifest.json").read_bytes(),
            "payloads": {name: (root / name).read_bytes() for name in PAYLOADS},
            "registry_raw": (repo_root() / "registry/semantic_registry.yaml").read_bytes(),
            "classifier_raw": (repo_root() / "configs/base_model/classifier.yaml").read_bytes(),
            "binding_raw": binding.read_bytes()}


def table(data, name):
    return pq.ParquetFile(pa.BufferReader(data["payloads"][name])).read(use_pandas_metadata=False)


def replace_table(data, name, mutate, schema=None):
    original = table(data, name)
    rows = original.to_pylist()
    mutate(rows)
    buffer = pa.BufferOutputStream()
    pq.write_table(pa.Table.from_pylist(rows, schema=original.schema if schema is None else schema), buffer)
    data["payloads"][name] = buffer.getvalue().to_pybytes()
    refresh(data)


def rebind(data, binding):
    import hashlib

    data["binding_raw"] = encoded(binding)
    digest = hashlib.sha256(data["binding_raw"]).hexdigest()
    configuration = json.loads(data["payloads"][CONFIG])
    configuration["bindings_sha256"] = digest
    data["payloads"][CONFIG] = encoded(configuration)
    manifest = json.loads(data["manifest_raw"])
    manifest["publication_identity"]["source_binding_sha256"] = digest
    manifest["publication_identity"]["source_binding_content_sha256"] = sha256_json(binding)
    manifest["training_source_contract_sha256"] = sha256_json(binding["runtime"]["training_source_contract"])
    manifest["publication_identity_sha256"] = sha256_json(manifest["publication_identity"])
    data["manifest_raw"] = encoded(manifest)
    refresh(data)


@pytest.fixture
def produced(release_fixture, tmp_path):
    """Rebuild the actual producer after a synthetic raw-source change, refreshing its receipts."""
    root, binding_path, binding = release_fixture

    def build(scenario="base"):
        studies = json.loads((root / "reports.json").read_bytes())
        finding = studies[0]["findings"][0]
        if scenario == "mixed":
            other = copy.deepcopy(finding)
            other.update(labels=["alveolar pattern"], boxes=[])
            studies[0]["findings"].append(other)
        elif scenario == "unlocalized":
            finding["boxes"] = []
        elif scenario == "precision":
            finding["boxes"][0][0] = 0.10000000000000003
        elif scenario == "conflict":
            studies[0]["findings"].append({"abnormal": False, "sentence_en": "Synthetic exact core absence."})
            binding["negative_sentence_whitelist"]["entries"] = [
                {"sentence_en": "Synthetic exact core absence.", "labels": ["consolidation"]}]
        elif scenario in {"qc", "qc_unsupported"}:
            image = root / "synthetic0.png"
            Image.fromarray(np.ones((10, 10), dtype=np.uint16)).save(image)
            frames = json.loads((root / "images.json").read_bytes())
            frames[0]["source"] = receipt(image, root)
            (root / "images.json").write_bytes(encoded(frames))
            binding["runtime"]["image_manifest"] = receipt(root / "images.json", root)
            if scenario == "qc_unsupported":
                binding["runtime"]["supported_features"].remove("consolidation")
        elif scenario == "unsupported_core_component":
            binding["runtime"]["supported_features"].remove("consolidation")
        elif scenario == "unsupported":
            binding["runtime"]["supported_features"].remove("box_n")
        elif scenario != "base":
            raise AssertionError("unknown synthetic fixture scenario")
        (root / "reports.json").write_bytes(encoded(studies))
        binding["runtime"]["sources"]["annotations"] = receipt(root / "reports.json", root)
        binding_path.write_bytes(encoded(binding))
        out = tmp_path / ("built-" + scenario)
        build_training_tables(load_release(binding_path, root=root), out)
        return captured(out, binding_path)

    return build


def test_actual_producer_native_boxes_and_complete_negatives_are_bound_without_admission(produced):
    data = produced()
    before = copy.deepcopy(data)
    result = verify_detector_geometry(**data)
    assert result["rows"] == 3
    assert result["geometry_counts"] == {"OBSERVED": 3, "official_boxes": 1, "present_core_findings": 1}
    assert all(result[name] is False for name in (
        "analysis_eligible", "real_input_admission", "upload_authorized", "historical_reference_authenticated",
        "manual_QC_verified", "full_stage_provenance_verified", "transport_geometry_verified"))
    assert len(result["remaining_requirements"]) == 4 and data == before
    refs = table(data, REFERENCE).to_pylist()
    assert refs[0]["official_boxes"] == [[1.0, 2.0, 6.0, 8.0]]
    assert refs[1]["official_boxes"] == refs[2]["official_boxes"] == []


@pytest.mark.parametrize("scenario,expected", [("unlocalized", "NOT_LOCALIZABLE"), ("mixed", "NOT_LOCALIZABLE"),
                                                ("qc", "QC_BLOCKED"), ("conflict", "UNCERTAIN")])
def test_actual_producer_nonobserved_geometry_stays_explicit_and_null(produced, scenario, expected):
    data = produced(scenario)
    before_y = data["payloads"][Y_TABLE]
    result = verify_detector_geometry(**data)
    first = table(data, REFERENCE).to_pylist()[0]
    assert first["box_state"] == expected and first["official_boxes"] is None
    assert result["geometry_counts"][expected] == 1
    assert result["geometry_counts"]["present_core_findings"] == (2 if scenario == "mixed" else 1)
    assert data["payloads"][Y_TABLE] == before_y and result["real_input_admission"] is False


def test_all_present_core_findings_are_checked_when_b_lineage_drops_the_unlocalized_one(produced):
    data = produced("mixed")
    first = table(data, B_TABLE).to_pylist()[0]["sample_id"]

    def drop(rows):
        for cell in rows:
            if cell["sample_id"] == first:
                lineage = json.loads(cell["lineage_json"])
                if cell["feature"].startswith("box_"):
                    lineage["finding_ids"] = [lineage["finding_ids"][0]]
                    cell["lineage_json"] = json.dumps(lineage)
    replace_table(data, LINEAGE, drop)
    with pytest.raises(DetectorGeometryError, match="complete core finding inventory"):
        verify_detector_geometry(**data)


def test_hash_consistent_b_lineage_and_reference_forgery_cannot_hide_a_mixed_positive(produced):
    data = produced("mixed")
    records = [json.loads(line) for line in data["payloads"][NORMALIZED].splitlines()]
    sample, finding = records[0]["meta"]["sample_id"], records[0]["findings"][0]
    values = geometry(finding["boxes"], 10, 10)

    def b(rows):
        for name, value in values.items():
            state = "NOT_APPLICABLE" if value is None else "OBSERVED"
            rows[0].update({name + "__value": value, name + "__state": state,
                            name + "__evidence": "E3_BOX_GEOMETRY" if state == "OBSERVED" else None})
    replace_table(data, B_TABLE, b)

    def lineage(rows):
        for cell in rows:
            if cell["sample_id"] == sample and cell["feature"] in values:
                item = json.loads(cell["lineage_json"])
                state = "NOT_APPLICABLE" if values[cell["feature"]] is None else "OBSERVED"
                item.update(state=state, evidence_tier="E3_BOX_GEOMETRY" if state == "OBSERVED" else None,
                            finding_ids=[finding["finding_id"]], upstream_reader_tier="E1_EXISTING_READER"
                            if state == "OBSERVED" else None)
                cell["lineage_json"] = json.dumps(item)
    replace_table(data, LINEAGE, lineage)
    replace_table(data, REFERENCE, lambda rows: rows[0].update(box_state="OBSERVED", official_boxes=finding["boxes"]))
    # All three file hashes and their partition pins are refreshed; Y and the full
    # normalized source inventory still prove that a second core finding is unlocalized.
    with pytest.raises(DetectorGeometryError, match="complete core finding inventory"):
        verify_detector_geometry(**data)


@pytest.mark.parametrize("mutation", ["frame", "width", "height", "patient", "order", "missing", "negative_null",
                                       "negative_box", "unlocalized_empty", "null_required", "nonfinite", "duplicate_box"])
def test_reference_rows_refuse_geometry_damage_even_after_file_hash_refresh(produced, mutation):
    data = produced("unlocalized" if mutation == "unlocalized_empty" else "base")

    def change(rows):
        if mutation == "frame":
            rows[0]["coordinate_frame"] = "letterbox_xyxy"
        elif mutation in {"width", "height"}:
            rows[0]["image_" + mutation] = 11
        elif mutation == "patient":
            rows[0]["patient_id"] = "PRIVATE_SYNTHETIC_PATIENT"
        elif mutation == "order":
            rows.reverse()
        elif mutation == "missing":
            rows.pop()
        elif mutation == "negative_null":
            rows[1]["official_boxes"] = None
        elif mutation == "negative_box":
            rows[1]["official_boxes"] = [[1.0, 2.0, 3.0, 4.0]]
        elif mutation == "unlocalized_empty":
            rows[0]["official_boxes"] = []
        elif mutation == "null_required":
            rows[0]["image_width"] = None
        elif mutation == "nonfinite":
            rows[0]["official_boxes"][0][0] = float("nan")
        else:
            rows[0]["official_boxes"] *= 2
    schema = None
    if mutation == "null_required":
        fields = list(table(data, REFERENCE).schema)
        fields[2] = pa.field("image_width", pa.int32())
        schema = pa.schema(fields)
    replace_table(data, REFERENCE, change, schema=schema)
    with pytest.raises(DetectorGeometryError) as refused:
        verify_detector_geometry(**data)
    assert "PRIVATE_SYNTHETIC_PATIENT" not in str(refused.value)


@pytest.mark.parametrize("mutation", ["float32", "dimensions_int64", "field_order", "metadata", "nullable"])
def test_reference_arrow_contract_is_exact(produced, mutation):
    data = produced()
    original = table(data, REFERENCE)
    fields = list(original.schema)
    if mutation == "float32":
        fields[-1] = pa.field("official_boxes", pa.list_(pa.list_(pa.float32(), 4)))
    elif mutation == "dimensions_int64":
        fields[2] = pa.field("image_width", pa.int64(), nullable=False)
    elif mutation == "field_order":
        fields.reverse()
    elif mutation == "nullable":
        fields[0] = pa.field("sample_id", pa.string())
    schema = pa.schema(fields, metadata={b"unexpected": b"metadata"} if mutation == "metadata" else None)
    replace_table(data, REFERENCE, lambda rows: None, schema=schema)
    with pytest.raises(DetectorGeometryError, match="schema"):
        verify_detector_geometry(**data)


def test_native_float64_coordinates_are_not_quantized_or_rewritten(produced):
    data = produced("precision")
    value = table(data, REFERENCE).to_pylist()[0]["official_boxes"][0][0]
    assert value != float(np.float32(value))
    before = copy.deepcopy(data)
    verify_detector_geometry(**data)
    assert data == before and table(data, REFERENCE).to_pylist()[0]["official_boxes"][0][0] == value


@pytest.mark.parametrize("mutation", ["absent", "wrong_tokens", "wrong_frame", "unfrozen"])
def test_missing_or_incompatible_source_binding_refuses_even_when_its_hash_is_rebound(produced, mutation):
    data = produced()
    binding = json.loads(data["binding_raw"])
    if mutation == "absent":
        binding["runtime"].pop("core_label_tokens")
    elif mutation == "wrong_tokens":
        binding["runtime"]["core_label_tokens"] = ["consolidation"]
    elif mutation == "wrong_frame":
        binding["runtime"]["box_frame"] = "normalized_centres"
    else:
        binding["status"] = "pending"
    rebind(data, binding)
    with pytest.raises(DetectorGeometryError):
        verify_detector_geometry(**data)


def test_unsupported_box_count_remains_a_refusal_not_an_empty_negative(produced):
    data = produced("unsupported")
    assert table(data, REFERENCE).to_pylist()[0]["box_state"] == "UNSUPPORTED"
    with pytest.raises(DetectorGeometryError, match="supported core and box-count"):
        verify_detector_geometry(**data)


@pytest.mark.parametrize("name", [REFERENCE, NORMALIZED, Y_TABLE, B_TABLE, LINEAGE])
def test_every_consumed_payload_is_hash_bound(produced, name):
    data = produced()
    data["payloads"][name] += b"PRIVATE_SYNTHETIC_BYTES"
    with pytest.raises(DetectorGeometryError, match="pinned file hash") as refused:
        verify_detector_geometry(**data)
    assert "PRIVATE_SYNTHETIC_BYTES" not in str(refused.value)


def test_pure_verifier_never_opens_source_references_and_does_not_change_y(produced):
    data = produced()
    before = copy.deepcopy(data)
    with (patch("builtins.open", side_effect=AssertionError("unexpected file access")),
          patch("io.open", side_effect=AssertionError("unexpected file access")),
          patch.object(Path, "open", side_effect=AssertionError("unexpected file access")),
          patch.object(Path, "read_bytes", side_effect=AssertionError("unexpected file access")),
          patch.object(Path, "read_text", side_effect=AssertionError("unexpected file access"))):
        result = verify_detector_geometry(**data)
    assert data == before and result["real_input_admission"] is False

@pytest.mark.parametrize("invalid", ["duplicate", "nonfinite", "overflow", "nonobject"])
def test_captured_normalized_json_refuses_ambiguity_after_hash_refresh(produced, invalid):
    data = produced()
    lines = data["payloads"][NORMALIZED].splitlines()
    if invalid == "duplicate":
        lines[0] = b'{"meta":null,' + lines[0][1:]
    elif invalid in {"nonfinite", "overflow"}:
        lines[0] = b'{"untrusted":' + (b"NaN" if invalid == "nonfinite" else b"1e999") + b',' + lines[0][1:]
    else:
        lines[0] = b'["PRIVATE_SYNTHETIC_VALUE"]'
    data["payloads"][NORMALIZED] = b"\n".join(lines) + b"\n"
    refresh(data)
    with pytest.raises(DetectorGeometryError) as refused:
        verify_detector_geometry(**data)
    assert "PRIVATE_SYNTHETIC_VALUE" not in str(refused.value)


@pytest.mark.parametrize("name", ["registry_raw", "binding_raw", "classifier_raw"])
def test_consumed_configuration_bytes_cannot_drift(produced, name):
    data = produced()
    data[name] += b"\n# changed captured bytes\n"
    with pytest.raises(DetectorGeometryError):
        verify_detector_geometry(**data)


def test_hash_consistent_y_forgery_does_not_turn_a_known_positive_into_an_empty_negative(produced):
    data = produced()
    replace_table(data, Y_TABLE, lambda rows: rows[0].update(Y_pcgr_core=0))
    manifest = json.loads(data["manifest_raw"])
    manifest["core_label_counts"] = {"0": 3}
    data["manifest_raw"] = encoded(manifest)
    before = copy.deepcopy(data)
    with pytest.raises(DetectorGeometryError, match="complete present-core inventory"):
        verify_detector_geometry(**data)
    assert data == before


def test_core_b_value_must_not_contradict_the_bound_positive_endpoint(produced):
    data = produced()
    replace_table(data, B_TABLE, lambda rows: rows[0].update(opacity_core__value=False))
    with pytest.raises(DetectorGeometryError, match="semantic state"):
        verify_detector_geometry(**data)


@pytest.mark.parametrize("pin", ["source_binding_content_sha256", "training_source_contract_sha256"])
def test_captured_binding_and_contract_pins_must_agree_before_table_access(produced, pin):
    data = produced()
    assert verify_detector_geometry(**data)["real_input_admission"] is False
    original = json.loads(data["manifest_raw"])
    binding = json.loads(data["binding_raw"])
    # A changed saved split-index receipt remains data here: never traverse it.
    # Refresh the binding byte/config/file hashes and both canonical content pins,
    # then retain precisely one historical claim that no longer matches the bytes.
    binding["runtime"]["training_source_contract"]["split_index"]["sha256"] = sha256_json({"synthetic_index": "changed"})
    rebind(data, binding)
    manifest = json.loads(data["manifest_raw"])
    if pin == "source_binding_content_sha256":
        manifest["publication_identity"][pin] = original["publication_identity"][pin]
        message = "source binding content"
    else:
        manifest[pin] = original[pin]
        message = "training source contract"
    manifest["publication_identity_sha256"] = sha256_json(manifest["publication_identity"])
    data["manifest_raw"] = encoded(manifest)
    before = copy.deepcopy(data)
    with (patch.object(pq, "ParquetFile", side_effect=AssertionError("table accessed before source identity checks")),
          pytest.raises(DetectorGeometryError, match=message)):
        verify_detector_geometry(**data)
    assert data == before


def test_bound_source_version_cannot_disagree_with_normalized_configuration_before_table_access(produced):
    data = produced()
    assert verify_detector_geometry(**data)["real_input_admission"] is False
    binding = json.loads(data["binding_raw"])
    binding["runtime"]["dataset_version"] = "different-synthetic-release"
    rebind(data, binding)
    before = copy.deepcopy(data)
    with (patch.object(pq, "ParquetFile", side_effect=AssertionError("table accessed before source version check")),
          pytest.raises(DetectorGeometryError, match="version")):
        verify_detector_geometry(**data)
    assert data == before


@pytest.mark.parametrize("claim", ["configuration", "publication_identity"])
def test_consumed_head_policy_claims_must_agree_before_table_access(produced, claim):
    data = produced()
    assert verify_detector_geometry(**data)["real_input_admission"] is False
    manifest = json.loads(data["manifest_raw"])
    if claim == "configuration":
        configuration = json.loads(data["payloads"][CONFIG])
        configuration["head_selection_policy"]["min_positive_train_studies"] += 1
        configuration["head_selection_policy_sha256"] = sha256_json(configuration["head_selection_policy"])
        data["payloads"][CONFIG] = encoded(configuration)
    else:
        manifest["publication_identity"]["head_policy_sha256"] = sha256_json({
            "min_positive_train_studies": manifest["head_selection_policy"]["min_positive_train_studies"] + 1})
        manifest["publication_identity_sha256"] = sha256_json(manifest["publication_identity"])
        data["manifest_raw"] = encoded(manifest)
    refresh(data)
    before = copy.deepcopy(data)
    with (patch.object(pq, "ParquetFile", side_effect=AssertionError("table accessed before head policy check")),
          pytest.raises(DetectorGeometryError, match="consumed head policy")):
        verify_detector_geometry(**data)
    assert data == before


def relabel_core_capture(data, index, state):
    """Crosslink a false Y state to geometry/B/lineage, preserving normalized/core assertions."""
    from collections import Counter

    import yaml

    sample = table(data, Y_TABLE).to_pylist()[index]["sample_id"]
    replace_table(data, Y_TABLE, lambda rows: rows[index].update(Y_pcgr_core=None, Y_pcgr_core__state=state))
    manifest = json.loads(data["manifest_raw"])
    manifest["core_label_counts"] = dict(Counter(str(row["Y_pcgr_core"]) for row in table(data, Y_TABLE).to_pylist()))
    data["manifest_raw"] = encoded(manifest)
    replace_table(data, REFERENCE, lambda rows: rows[index].update(box_state="UNCERTAIN", official_boxes=None))
    registry = yaml.safe_load(data["registry_raw"])
    features = {feature["name"] for feature in registry["features"] if feature["family"] == "box_geometry"}

    def b(rows):
        for name in features:
            rows[index].update({name + "__value": None, name + "__state": "UNCERTAIN", name + "__evidence": None})
    replace_table(data, B_TABLE, b)

    def lineage(rows):
        for cell in rows:
            if cell["sample_id"] == sample and cell["feature"] in features:
                item = json.loads(cell["lineage_json"])
                item.update(state="UNCERTAIN", evidence_tier=None, upstream_reader_tier=None)
                cell["lineage_json"] = json.dumps(item, sort_keys=True)
    replace_table(data, LINEAGE, lineage)


@pytest.mark.parametrize("index,state", [(0, "UNCERTAIN"), (0, "CONFLICT"), (1, "UNCERTAIN"), (1, "CONFLICT")])
def test_rehashed_observed_y_cannot_be_demoted_with_matching_geometry(produced, index, state):
    data = produced()
    assert verify_detector_geometry(**data)["real_input_admission"] is False
    normalized = data["payloads"][NORMALIZED]
    core = [(row["opacity_core__value"], row["opacity_core__state"]) for row in table(data, B_TABLE).to_pylist()]
    relabel_core_capture(data, index, state)
    assert data["payloads"][NORMALIZED] == normalized
    assert [(row["opacity_core__value"], row["opacity_core__state"]) for row in table(data, B_TABLE).to_pylist()] == core
    before = copy.deepcopy(data)
    with pytest.raises(DetectorGeometryError, match="Core endpoint state/value"):
        verify_detector_geometry(**data)
    assert data == before


def test_actual_conflict_y_cannot_be_relabelled_uncertain(produced):
    data = produced("conflict")
    assert verify_detector_geometry(**data)["real_input_admission"] is False
    assert table(data, Y_TABLE).to_pylist()[0]["Y_pcgr_core__state"] == "CONFLICT"
    replace_table(data, Y_TABLE, lambda rows: rows[0].update(Y_pcgr_core__state="UNCERTAIN"))
    with pytest.raises(DetectorGeometryError, match="Core endpoint state/value"):
        verify_detector_geometry(**data)


@pytest.mark.parametrize("scenario", ["unsupported_core_component", "qc_unsupported"])
def test_actual_producer_unsupported_core_component_keeps_existing_endpoint_and_qc(produced, scenario):
    data = produced(scenario)
    before = copy.deepcopy(data)
    result = verify_detector_geometry(**data)
    row = table(data, B_TABLE).to_pylist()[0]
    label = table(data, Y_TABLE).to_pylist()[0]
    assert row["consolidation__state"] == "UNSUPPORTED" and row["consolidation__evidence"] == "E5_UNSUPPORTED"
    assert label["Y_pcgr_core__state"] == ("QC_BLOCKED" if scenario == "qc_unsupported" else "OBSERVED")
    assert label["Y_pcgr_core"] == (None if scenario == "qc_unsupported" else 1)
    assert result["real_input_admission"] is False and data == before


def test_supported_component_cannot_contradict_normalized_assertions_after_lineage_hash_refresh(produced):
    data = produced()
    sample = table(data, B_TABLE).to_pylist()[0]["sample_id"]
    replace_table(data, B_TABLE, lambda rows: rows[0].update(consolidation__value=None,
                                                          consolidation__state="UNCERTAIN", consolidation__evidence=None))

    def lineage(rows):
        for cell in rows:
            if cell["sample_id"] == sample and cell["feature"] == "consolidation":
                item = json.loads(cell["lineage_json"])
                item.update(state="UNCERTAIN", evidence_tier=None)
                cell["lineage_json"] = json.dumps(item, sort_keys=True)
    replace_table(data, LINEAGE, lineage)
    with pytest.raises(DetectorGeometryError, match="Core semantic state/value"):
        verify_detector_geometry(**data)


def _kernel_control(scenario):
    """Normalized synthetic kernel controls; no claim these are original raw annotations."""
    from cxr_audit.semantics.build_b import synthetic_record

    record = synthetic_record(negative_category=scenario == "normal")
    present = {"finding_id": "synthetic-present", "assertion": "present", "labels": ["consolidation"],
               "location_tokens": [], "descriptor_tokens": [], "evidence_tier": "E2_REPORT_REVIEWED",
               "localization_status": "unlocalized", "boxes": [], "box_set": "official"}
    if scenario in {"positive", "positive_uncertain", "conflict", "qc", "unsupported", "qc_unsupported"}:
        record["findings"].append(copy.deepcopy(present))
    if scenario in {"uncertain", "positive_uncertain"}:
        record["findings"].append({**present, "finding_id": "synthetic-uncertain", "assertion": "uncertain",
                                   "labels": ["alveolar pattern"]})
    if scenario == "conflict":
        record["findings"].append({**present, "finding_id": "synthetic-absent", "assertion": "absent"})
    if scenario == "incomplete":
        record["inventory_complete"] = False
    if scenario in {"qc", "qc_unsupported"}:
        record["meta"]["qc_nonconstant"] = False
    if scenario in {"unsupported", "qc_unsupported"}:
        record["supported_features"].remove("consolidation")
    return record


_CORE_CONTROLS = [
    ("positive", 1, "OBSERVED"), ("normal", 0, "OBSERVED"), ("unmentioned", 0, "OBSERVED"),
    ("incomplete", None, "UNCERTAIN"), ("uncertain", None, "UNCERTAIN"), ("conflict", None, "CONFLICT"),
    ("positive_uncertain", 1, "OBSERVED"), ("qc", None, "QC_BLOCKED"), ("unsupported", 1, "OBSERVED"),
    ("qc_unsupported", None, "QC_BLOCKED"),
]


@pytest.mark.parametrize("scenario,value,state", _CORE_CONTROLS)
def test_shared_rules_preserve_existing_endpoint_and_b_states(scenario, value, state):
    from cxr_audit.semantics import assertions, build_b

    assert build_b.resolve_assertion is assertions.resolve_assertion
    assert build_b.CORE == assertions.CORE and build_b.NEGATIVE_TIERS == assertions.NEGATIVE_TIERS
    record = _kernel_control(scenario)
    current = build_b.extract(copy.deepcopy(record))
    assert (current[2]["value"], current[2]["state"]) == (value, state)
    from cxr_audit.data.detector_geometry import _core_reference

    registry = build_b.load_registry()
    features = {item["name"]: item for item in registry["features"]}
    tokens = {token for name in assertions.CORE for token in features[name]["pcgr_tokens"]}
    has_present = any(finding["assertion"] == "present" and tokens.intersection(finding["labels"])
                      for finding in record["findings"])
    cells, derived_value, derived_state = _core_reference(record, registry, has_present)
    assert (derived_value, derived_state) == (value, state)
    for name, cell in cells.items():
        assert [current[0][name + suffix] for suffix in ("__value", "__state", "__evidence")] == list(cell[:3])


@pytest.mark.parametrize("scenario", [item[0] for item in _CORE_CONTROLS])
def test_shared_rules_match_exact_prior_producer_bytes(scenario):
    import hashlib
    import importlib.util
    import os

    from cxr_audit.semantics import build_b

    path = os.environ.get("CXR_S1_ENDPOINT_BASELINE")
    if path is None:
        pytest.skip("Exact prior producer source needed for complete byte-equivalence control")
    record = _kernel_control(scenario)
    current = build_b.extract(copy.deepcopy(record))
    baseline_path = Path(path)
    assert hashlib.sha256(baseline_path.read_bytes()).hexdigest() == "7022f20dda8520535d982377c0feaa3702980b9e4cf4cfbf23e3e5e8c26b001a"
    spec = importlib.util.spec_from_file_location("synthetic_endpoint_prior_producer", baseline_path)
    baseline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)
    prior = baseline.extract(copy.deepcopy(record))
    assert json.dumps(current, sort_keys=True, separators=(",", ":")) == json.dumps(prior, sort_keys=True, separators=(",", ":"))


def test_pure_shared_assertion_import_does_not_load_producer_or_read_configuration():
    import subprocess
    import sys

    script = """
from pathlib import Path
from unittest.mock import patch
import sys
with patch.object(Path, 'read_bytes', side_effect=AssertionError('unexpected source/config read')), \\
     patch.object(Path, 'read_text', side_effect=AssertionError('unexpected source/config read')):
    from cxr_audit.semantics.assertions import CORE, core_endpoint, resolve_assertion, resolve_union
assert 'cxr_audit.semantics.build_b' not in sys.modules
assert CORE == ('alveolar_pattern', 'consolidation', 'infiltrates')
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_shared_union_preserves_existing_mixed_negative_tier_choice():
    from cxr_audit.semantics.assertions import resolve_union

    cells = [(False, "OBSERVED", tier, [str(index)]) for index, tier in enumerate(
        ("E2_REPORT_REVIEWED", "E2L_REPORT_LLM", "E2N_NORMAL_STUDY"))]
    assert resolve_union(cells) == (False, "OBSERVED", "E2N_NORMAL_STUDY", ["0", "1", "2"])
    cells.append((None, "CONFLICT", None, ["conflict"]))
    cells.append((True, "OBSERVED", "E2_REPORT_REVIEWED", ["positive"]))
    assert resolve_union(cells)[1] == "CONFLICT"


def test_record_supported_features_must_match_captured_contract_before_core_recomputation(produced):
    from cxr_audit.data import detector_geometry

    data = produced()
    records = [json.loads(line) for line in data["payloads"][NORMALIZED].splitlines()]
    records[0]["supported_features"].remove("consolidation")
    data["payloads"][NORMALIZED] = b"\n".join(json.dumps(record, sort_keys=True).encode("utf-8") for record in records) + b"\n"
    refresh(data)
    calls = []

    def unexpected(*args):
        calls.append(True)
        raise AssertionError("core recomputation preceded supported-feature binding")
    with (patch.object(detector_geometry, "_core_reference", side_effect=unexpected),
          pytest.raises(DetectorGeometryError)):
        verify_detector_geometry(**data)
    assert calls == []
