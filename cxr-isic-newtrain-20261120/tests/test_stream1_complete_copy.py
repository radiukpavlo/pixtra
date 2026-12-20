"""Actual-file generator-bound placement component through the single S03 CLI."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import test_stream1_copy_io as copy_tests

from cxr_audit import cli
from cxr_audit.cloud import complete_copy as cc
from cxr_audit.cloud import complete_placement as cp
from cxr_audit.cloud import copy_io as ci
from cxr_audit.cloud import synthetic_validation as sv
from cxr_audit.provenance import acceptance_components as ac

bundle = copy_tests.bundle
small_release = copy_tests.small_release
release_fixture = copy_tests.release_fixture
source = copy_tests.source


@pytest.fixture
def train_capture(source):
    # The native source fixture renders equal canvases. Keep every source row,
    # label and state, packing 13+11 rows into distinct fixture shards so P3's
    # multi-shard prefix and no-repeated-digest rules are both exercised.
    return copy_tests.captured.__wrapped__(source, SimpleNamespace(param=13))


@pytest.fixture
def complete(train_capture, tmp_path):
    initial_report = copy_tests.run(train_capture)
    metadata = tmp_path / "initial-component"
    metadata.mkdir()
    initial = metadata / "canvas_descriptor.json"
    initial.write_bytes(cp._canonical(initial_report["canvas_descriptor"]["content"]))
    spec = {"schema": sv.SCHEMA, "seed": 17, "n": 3}
    k = len(initial_report["canvas_descriptor"]["content"]["shards"])
    generated = sv.generate(spec, secret=copy_tests.SECRET, shard_size=train_capture["document"]["shard_size"], start_index=k)
    root = tmp_path / "generated-copy"
    root.mkdir()
    rows = root / "rows.parquet"
    rows.write_bytes(generated["rows_raw"])
    shards = []
    for index, raw in generated["shards"].items():
        path = root / f"canvas-{index:06d}.npy"
        path.write_bytes(raw)
        shards.append({"index": index, "file": copy_tests.ref(path)})
    doc = {"schema": cc.CAPTURE_SCHEMA, "scope": cc.SCOPE,
           "train_capture": copy_tests.ref(train_capture["path"]), "initial_descriptor": copy_tests.ref(initial),
           "fixture": spec, "validation_copy_root": str(root), "validation_rows": copy_tests.ref(rows),
           "validation_shards": shards}
    capture = tmp_path / "complete-capture.json"
    capture.write_text(json.dumps(doc))
    return {"train": train_capture, "initial_report": initial_report, "doc": doc, "capture": capture,
            "out": tmp_path / "complete-output" / "training_copy_inspection.json",
            "standalone": tmp_path / "standalone" / "canvas_descriptor.json", "validation_root": root}


def run(data, *, standalone=False):
    data["capture"].write_text(json.dumps(data["doc"]))
    return ci.inspect_training_copy(descriptor=data["capture"], key_path=data["train"]["key"], out=data["out"],
        code_execution=data["train"]["source"]["execution"],
        descriptor_out=data["standalone"] if standalone else None)


def test_actual_cli_preserves_train_prefix_and_generator_only_authority(complete, capsys):
    data = complete
    before = data["train"]["table"].read_bytes()
    assert cli.main(["S03", "--run-id", "synthetic-complete-copy", "--inspect-training-copy", str(data["capture"]),
        "--hmac-key", str(data["train"]["key"]), "--out", str(data["out"]),
        "--canvas-descriptor-out", str(data["standalone"])]) == 0
    report = json.loads(data["out"].read_bytes())
    initial = data["initial_report"]["canvas_descriptor"]["content"]
    content = report["canvas_descriptor"]["content"]
    assert content["shards"][:len(initial["shards"])] == initial["shards"]
    assert content["heads"] == initial["heads"] and data["train"]["table"].read_bytes() == before
    assert report["rows_compared"] == 27 and report["validation_rows"] == 3
    assert report["train_comparison"]["all_pixels_labels_masks_geometry_folds_equal"] is True
    assert report["actual_file_snapshot_verified"] is True
    assert report["train_prefix_preserved"]
    assert report["validation_side"] == "GENERATOR_SYNTHETIC"
    assert report["train_side_classification"] == "UNCLASSIFIED_NATIVE_GRAPH"
    assert report["population_comparison_scope"] == "generator_fixture_only"
    assert report["labels_assessed"] is False and report["label_key_bijection_verified"] is None
    assert all(report[k] is False for k in ("validation_population_bound_to_s01", "patient_partition_disjointness_verified",
        "accepted_first_package_verified", "authorized_delta_verified", "protocol_tag_verified", "submitted_OSF_verified",
        "manifest_specific_HG9_verified", "final_heads_verified", "shared_acceptance_verified",
        "original_source_authenticated", "computational_QC_accepted", "final_acceptance", "analysis_eligible", "upload_authorized"))
    assert data["standalone"].read_bytes() == cp._canonical(content)
    text = data["out"].read_text()
    assert str(data["validation_root"]) not in text and copy_tests.SECRET.decode() not in text
    assert "SYNTHETIC_VALIDATION_" not in text
    assert all(row["upload_key"] not in text for row in cp.decode_placement(Path(data["doc"]["validation_rows"]["path"]).read_bytes()))
    summary = json.loads(capsys.readouterr().out)
    assert set(summary) == {"schema", "status", "rows_compared", "analysis_eligible", "upload_authorized"}


class ValidationAccess(BaseException):
    """Sentinel intentionally passes through all private-error redaction."""


def guard_validation_access(data, monkeypatch):
    paths = {data["validation_root"], Path(data["doc"]["validation_rows"]["path"]),
             *[Path(item["file"]["path"]) for item in data["doc"]["validation_shards"]]}
    def wrap(function):
        def guarded(path, *args, **kwargs):
            if Path(path) in paths:
                raise ValidationAccess("validation access reached")
            return function(path, *args, **kwargs)
        return guarded
    monkeypatch.setattr(cc.cs, "_path", wrap(cc.cs._path))
    monkeypatch.setattr(ac, "_training_path", wrap(ac._training_path))
    for name in ("is_file", "is_dir", "iterdir", "stat", "lstat", "open", "read_bytes"):
        monkeypatch.setattr(Path, name, wrap(getattr(Path, name)))


@pytest.mark.parametrize("target", ["table", "shard", "spec", "labels"])
def test_invalid_generator_declarations_refuse_before_any_validation_path_open(complete, monkeypatch, target):
    data = complete
    guard_validation_access(data, monkeypatch)
    if target == "table": data["doc"]["validation_rows"]["sha256"] = "0" * 64
    elif target == "shard": data["doc"]["validation_shards"][0]["file"]["sha256"] = "0" * 64
    elif target == "spec": data["doc"]["fixture"]["n"] = 65
    else: data["doc"]["validation_labels"] = {"path": "/must-not-open.parquet"}
    with pytest.raises(ac.ComponentInspectionError, match="Generator-bound placement inspection refused"):
        run(data)
    assert not data["out"].exists()


def test_valid_generator_declarations_reach_the_same_access_guard(complete, monkeypatch):
    guard_validation_access(complete, monkeypatch)
    with pytest.raises(ValidationAccess, match="validation access reached"):
        run(complete)
    assert not complete["out"].exists()


@pytest.mark.parametrize("field,value", [("n", 0), ("n", True), ("n", 65), ("seed", -1),
                                         ("seed", True), ("seed", 2**32), ("schema", "unknown")])
def test_generator_spec_is_bounded_and_versioned(field, value):
    spec = {"schema": sv.SCHEMA, "seed": 17, "n": 1}
    spec[field] = value
    with pytest.raises(cp.PlacementError):
        sv.generate(spec, secret=copy_tests.SECRET, shard_size=2, start_index=1)


@pytest.mark.parametrize("kind", ["undeclared_bytes", "forged_declaration", "changed_seed"])
def test_actual_validation_copy_cannot_replace_generated_content(complete, kind):
    data = complete
    item = data["doc"]["validation_shards"][0]
    path = Path(item["file"]["path"])
    if kind == "changed_seed": data["doc"]["fixture"]["seed"] = 18
    else:
        path.write_bytes(b"PRIVATE_SYNTHETIC_BAD_PAYLOAD")
        if kind == "forged_declaration": item["file"] = copy_tests.ref(path)
    with pytest.raises(ac.ComponentInspectionError) as exc:
        run(data)
    assert "PRIVATE_SYNTHETIC_BAD_PAYLOAD" not in str(exc.value) and not data["out"].exists()


def test_initial_prefix_tampering_cannot_be_blessed_by_updated_capture_hash(complete):
    data = complete
    path = Path(data["doc"]["initial_descriptor"]["path"])
    initial = json.loads(path.read_bytes())
    initial["shards"][0]["n"] += 1
    path.write_bytes(cp._canonical(initial))
    data["doc"]["initial_descriptor"] = copy_tests.ref(path)
    with pytest.raises(ac.ComponentInspectionError): run(data)
    assert not data["out"].exists()


@pytest.mark.parametrize("kind", ["source_inode", "copy_inode", "symlink", "extra_member"])
def test_validation_files_are_distinct_and_directory_membership_exact(complete, kind):
    data = complete
    target = Path(data["doc"]["validation_rows"]["path"])
    other = Path(data["doc"]["validation_shards"][0]["file"]["path"])
    if kind == "extra_member": (data["validation_root"] / "undeclared.bin").write_bytes(b"synthetic")
    else:
        target.unlink()
        if kind == "source_inode": os.link(data["train"]["table"], target)
        elif kind == "copy_inode": os.link(other, target)
        else: target.symlink_to(other)
    with pytest.raises(ac.ComponentInspectionError): run(data)
    assert not data["out"].exists()


def test_source_or_copy_drift_prevents_report_publication(complete, monkeypatch):
    data = complete
    original = cp.compare_complete_placement
    def changed(**kwargs):
        result = original(**kwargs)
        path = Path(data["doc"]["validation_rows"]["path"])
        path.write_bytes(path.read_bytes() + b"changed")
        return result
    monkeypatch.setattr(cp, "compare_complete_placement", changed)
    with pytest.raises(ac.ComponentInspectionError): run(data)
    assert not data["out"].exists()


def test_late_report_failure_preserves_exact_incomplete_standalone(complete, monkeypatch):
    data = complete
    original = ac._publish_new
    def fail_report(path, content, verify):
        if path == data["out"]:
            raise OSError("synthetic late publication failure")
        return original(path, content, verify)
    monkeypatch.setattr(ac, "_publish_new", fail_report)
    with pytest.raises(ac.ComponentInspectionError): run(data, standalone=True)
    assert data["standalone"].exists() and not data["out"].exists()
    before = data["standalone"].read_bytes()
    with pytest.raises(ac.ComponentInspectionError): run(data, standalone=True)
    assert data["standalone"].read_bytes() == before


def test_train_copy_memory_cap_refuses_whole_component_without_subsetting(complete):
    data = complete
    path = Path(data["doc"]["train_capture"]["path"])
    capture = json.loads(path.read_bytes())
    capture["shards"][0]["file"]["bytes"] = cc.MAX_TRAIN_COPY_BYTES + 1
    path.write_text(json.dumps(capture))
    data["doc"]["train_capture"] = copy_tests.ref(path)
    with pytest.raises(ac.ComponentInspectionError): run(data)
    assert not data["out"].exists()



def test_generator_is_seeded_repeatable_and_contains_no_outcome_fields():
    spec = {"schema": sv.SCHEMA, "seed": 17, "n": 2}
    first = sv.generate(spec, secret=copy_tests.SECRET, shard_size=2, start_index=1)
    second = sv.generate(spec, secret=copy_tests.SECRET, shard_size=2, start_index=1)
    other = sv.generate({**spec, "seed": 18}, secret=copy_tests.SECRET, shard_size=2, start_index=1)
    assert first == second and first["shards"] != other["shards"]
    assert all(set(row) == {"source_id", "shard", "offset"} for row in first["source_rows"])
    assert list(first["shards"]) == [1] and len(cp.decode_placement(first["rows_raw"])) == 2



def test_out_of_order_native_capture_retains_two_shard_canonical_prefix(complete):
    data = complete
    initial = data["initial_report"]["canvas_descriptor"]["content"]
    assert [entry["n"] for entry in initial["shards"]] == [13, 11]
    path = data["train"]["path"]
    native = json.loads(path.read_bytes())
    native["shards"].reverse()
    assert [item["index"] for item in native["shards"]] == [1, 0]
    path.write_text(json.dumps(native))
    data["doc"]["train_capture"] = copy_tests.ref(path)
    before = data["train"]["table"].read_bytes()
    report = run(data)
    assert report["train_shards"] == 2 and report["validation_shards"] == 1
    assert report["canvas_descriptor"]["content"]["shards"][:2] == initial["shards"]
    assert data["train"]["table"].read_bytes() == before
    assert {row["shard"] for row in cp.decode_placement(Path(data["doc"]["validation_rows"]["path"]).read_bytes())} == {2}
