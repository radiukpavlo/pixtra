"""Actual synthetic source/copy files and explicit typed-null geometry boundary."""
import copy
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import test_stream1_copy_source as source_tests

from cxr_audit import cli
from cxr_audit.cloud import copy_io as ci
from cxr_audit.cloud import typed_transport as tt
from cxr_audit.cloud.staging import plan_transport_rows
from cxr_audit.provenance import acceptance_components as ac
from cxr_audit.provenance.hashing import sha256_file

bundle = source_tests.bundle
small_release = source_tests.small_release
release_fixture = source_tests.release_fixture
source = source_tests.source
SECRET = b"synthetic-local-copy-key-never-a-real-key"


def ref(path):
    return {"path": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size}


@pytest.fixture
def captured(source, request):
    graph = json.loads(source["graph_path"].read_bytes())
    nodes, _ = ac._nodes(graph)
    roles = {node["role"]: node for node in nodes.values()}
    manifest = json.loads(source["candidate"].read_bytes())
    arrays = []
    try:
        rows = ci._source_rows(ac._Snapshot(), roles, nodes, manifest, arrays)
        heads = manifest["head_order"]
        size = getattr(request, "param", 7)
        plan = plan_transport_rows([row["source_id"] for row in rows], SECRET, partition="train", shard_size=size)
        copied_rows, packed = [], {}
        for assignment in plan:
            row = rows[assignment.source_position]
            packed.setdefault(assignment.shard, []).append(row["canvas"].copy())
            copied_rows.append({"upload_key": assignment.upload_key, "partition": "train",
                                "shard": assignment.shard, "offset": assignment.offset,
                                "shape": [512, 512], "dtype": "float32", "outer_fold": row["outer_fold"],
                                **{key: copy.deepcopy(row[key]) for key in ("labels", "label_mask", "box_state", "boxes")}})
        root = source["out"].parent / "distinct-copy"
        root.mkdir()
        shards = []
        for index, values in packed.items():
            path = root / f"canvas-{index:06d}.npy"
            np.save(path, np.stack(values), allow_pickle=False)
            shards.append({"index": index, "file": ref(path)})
        table = root / "rows.parquet"
        table.write_bytes(tt.encode(copied_rows, heads))
        descriptor = {"schema": ci.CAPTURE_SCHEMA, "table_schema": tt.TABLE_SCHEMA, "scope": "padchest_gr/train",
                      "source_graph": ref(source["graph_path"]), "numeric_receipt": ref(source["numeric"]),
                      "head_order": heads, "shard_size": size, "copy_root": str(root), "table": ref(table), "shards": shards}
        capture = source["out"].parent / "capture.json"
        capture.write_text(json.dumps(descriptor))
        key = source["out"].parent / "synthetic-key.bin"
        key.write_bytes(SECRET)
        return {"source": source, "document": descriptor, "path": capture, "key": key, "rows": copied_rows,
                "out": source["out"].parent / "training_copy_inspection.json", "table": table}
    finally:
        for array in arrays:
            array._mmap.close()


def run(data):
    return ci.inspect_training_copy(descriptor=data["path"], key_path=data["key"], out=data["out"],
                                    code_execution=data["source"]["execution"])


def rewrite(data, *, table=False):
    if table:
        out = io.BytesIO()
        pq.write_table(pa.Table.from_pylist(data["rows"], schema=tt.schema()), out, version="2.6",
                       data_page_version="1.0", compression="NONE", use_dictionary=False,
                       write_statistics=False, store_schema=True, row_group_size=65536)
        data["table"].write_bytes(out.getvalue())
        data["document"]["table"] = ref(data["table"])
    data["path"].write_text(json.dumps(data["document"]))


def test_actual_distinct_copy_all_rows_and_null_state_without_admission(captured):
    result = run(captured)
    assert result["rows_compared"] == 24 and result["shards_compared"] == 4
    assert result["actual_copy_files_snapshot_verified"] and result["HMAC_content_comparison_performed"]
    assert result["status"] == "CONTENT_COPY_VERIFIED_NOT_ACCEPTED"
    for key in ("analysis_eligible", "upload_authorized", "real_input_admission", "original_source_authenticated",
                "manual_QC_verified", "complete_frozen_heads_verified", "shared_acceptance_receipt_written"):
        assert result[key] is False
    text = captured["out"].read_text()
    assert SECRET.decode() not in text and sha256_file(captured["key"]) not in text
    assert "synthetic-private" not in text and str(captured["key"].parent) not in text
    assert json.loads(text) == result
    with pytest.raises(ac.ComponentInspectionError, match="new"):
        run(captured)


@pytest.mark.parametrize("damage", ["pixel", "fold", "label", "mask", "position", "key", "drop-row", "head",
                                    "unknown-file", "trailer", "metadata", "numeric", "box-state"])
def test_actual_copy_refuses_corruption_even_with_refreshed_copy_hashes(captured, damage):
    data, doc = captured, captured["document"]
    if damage == "pixel":
        entry = doc["shards"][-1]
        path = Path(entry["file"]["path"])
        values = np.load(path, allow_pickle=False)
        values[-1, 17, 3] = 0.123456
        np.save(path, values, allow_pickle=False)
        entry["file"] = ref(path)
    elif damage == "fold":
        data["rows"][-1]["outer_fold"] = (data["rows"][-1]["outer_fold"] + 1) % 5
    elif damage == "label":
        data["rows"][-1]["labels"][-1] = 1 - data["rows"][-1]["labels"][-1]
    elif damage == "mask":
        data["rows"][-1]["label_mask"][-1] = 0
        data["rows"][-1]["labels"][-1] = 0
    elif damage == "position":
        data["rows"][-1]["offset"] += 1
    elif damage == "key":
        data["key"].write_bytes(b"another-synthetic-wrong-key-32-bytes")
    elif damage == "drop-row":
        data["rows"].pop()
    elif damage == "head":
        doc["head_order"] = doc["head_order"][:-1]
    elif damage == "unknown-file":
        (Path(doc["copy_root"]) / "undeclared.bin").write_bytes(b"synthetic")
    elif damage == "trailer":
        entry = doc["shards"][0]
        path = Path(entry["file"]["path"])
        path.write_bytes(path.read_bytes() + b"hidden synthetic payload")
        entry["file"] = ref(path)
    elif damage == "metadata":
        table = pq.read_table(data["table"]).replace_schema_metadata({b"extra": b"synthetic"})
        pq.write_table(table, data["table"])
        doc["table"] = ref(data["table"])
    elif damage == "numeric":
        numeric = Path(doc["numeric_receipt"]["path"])
        payload = json.loads(numeric.read_bytes())
        payload["included"] -= 1
        numeric.write_text(json.dumps(payload))
        doc["numeric_receipt"] = ref(numeric)
    elif damage == "box-state":
        row = next(row for row in data["rows"] if row["box_state"] == "NOT_LOCALIZABLE")
        row["box_state"], row["boxes"] = "OBSERVED", [[0.0, 0.0, 1.0, 1.0]]
    rewrite(data, table=damage in {"fold", "label", "mask", "position", "drop-row", "box-state"})
    with pytest.raises(ac.ComponentInspectionError):
        run(data)
    assert not data["out"].exists()


def test_version_refusal_precedes_source_key_table_io(tmp_path, monkeypatch):
    descriptor = tmp_path / "capture.json"
    descriptor.write_text(json.dumps({"schema": "cxr_audit.training_copy_capture/1"}))
    def forbidden(*args, **kwargs):
        raise AssertionError("source IO must not occur")
    monkeypatch.setattr(ci, "_ref", forbidden)
    with pytest.raises(ac.ComponentInspectionError, match="explicit v2"):
        ci.inspect_training_copy(descriptor=descriptor, key_path=tmp_path / "missing.bin",
                                 out=tmp_path / "training_copy_inspection.json", code_execution=None)


@pytest.mark.parametrize("label,mask,state,boxes", [
    (1, 1, "OBSERVED", [[0.0, -0.0, 2.0, 3.0]]), (0, 1, "OBSERVED", []),
    (1, 1, "NOT_LOCALIZABLE", None), (0, 0, "UNCERTAIN", None), (0, 0, "QC_BLOCKED", None),
])
def test_typed_geometry_valid_states(label, mask, state, boxes):
    row = {"labels": [label], "label_mask": [mask], "box_state": state, "boxes": boxes}
    result = tt.geometry(row, 1)
    assert (result is None) == (boxes is None)


@pytest.mark.parametrize("update", [
    {"boxes": []}, {"box_state": "UNCERTAIN"}, {"label_mask": [False]},
    {"boxes": [[0.0, 0.0, 0.0, 3.0]]}, {"boxes": [[0, 0, 2, 3]]},
    {"boxes": [[0.0, 0.0, float("nan"), 3.0]]}, {"boxes": None},
])
def test_typed_geometry_invalid_states(update):
    row = {"labels": [1], "label_mask": [1], "box_state": "OBSERVED", "boxes": [[0.0, 0.0, 2.0, 3.0]], **update}
    with pytest.raises(PermissionError):
        tt.geometry(row, 1)


def test_cli_orphan_key_and_mixed_modes_refuse_before_io(tmp_path, capsys):
    assert cli.main(["S03", "--hmac-key", str(tmp_path / "missing")]) != 0
    assert cli.main(["S03", "--inspect-training-copy", str(tmp_path / "missing"), "--dry-run"]) != 0
    assert not list(tmp_path.iterdir())
    capsys.readouterr()


@pytest.mark.parametrize("alias", ["source", "copy"])
def test_actual_copy_inode_alias_refused(captured, alias):
    doc = captured["document"]
    target = Path(doc["shards"][0]["file"]["path"])
    if alias == "source":
        graph = json.loads(captured["source"]["graph_path"].read_bytes())
        unit = next(node for node in graph["artifacts"] if node["role"] == "s02_unit")
        original = Path(unit["path"]).parent / "canvases.npy"
    else:
        original = Path(doc["shards"][1]["file"]["path"])
    target.unlink()
    target.hardlink_to(original)
    doc["shards"][0]["file"] = ref(target)
    rewrite(captured)
    with pytest.raises(ac.ComponentInspectionError, match="alias"):
        run(captured)
    assert not captured["out"].exists()


@pytest.mark.parametrize("change", ["key", "replace-copy", "extra-file"])
def test_copy_publication_rechecks_captured_inputs_and_membership(captured, monkeypatch, change):
    publish = ac._publish_new
    def changed(out, report, verify):
        if change == "key":
            captured["key"].write_bytes(b"different-synthetic-key-32-plus-bytes")
        elif change == "replace-copy":
            target = Path(captured["document"]["shards"][0]["file"]["path"])
            replacement = target.with_suffix(".replacement")
            replacement.write_bytes(target.read_bytes())
            replacement.replace(target)
        else:
            (Path(captured["document"]["copy_root"]) / "unexpected.bin").write_bytes(b"synthetic")
        return publish(out, report, verify)
    monkeypatch.setattr(ac, "_publish_new", changed)
    with pytest.raises(ac.ComponentInspectionError):
        run(captured)
    assert not captured["out"].exists()


def test_single_stage_cli_compares_actual_synthetic_copy(captured, capsys):
    assert cli.main(["S03", "--run-id", "synthetic-actual-copy", "--inspect-training-copy", str(captured["path"]),
                     "--hmac-key", str(captured["key"]), "--out", str(captured["out"]),
                     "--canvas-descriptor-out", str(captured["out"].parent / "canvas_descriptor.json")]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["rows_compared"] == 24 and result["upload_authorized"] is False
    assert result["status"] == "CONTENT_COPY_VERIFIED_NOT_ACCEPTED"
    published = json.loads(captured["out"].read_bytes())
    assert published["canvas_descriptor"]["content"]["schema"] == "cxr_audit.padchest_canvases/2"
    assert published["canvas_descriptor"]["accepted"] is False
    assert sha256_file(captured["out"].parent / "canvas_descriptor.json") == published["canvas_descriptor"]["sha256"]


def test_v2_copy_geometry_preserves_signed_zero_bits():
    row = {"source_id": "synthetic-only", "canvas": np.zeros((512, 512), np.float32), "outer_fold": 0,
           "labels": [1], "label_mask": [1], "box_state": "OBSERVED", "boxes": [[-0.0, 0.0, 1.0, 1.0]]}
    assignment = plan_transport_rows([row["source_id"]], SECRET, partition="train", shard_size=2)[0]
    target = {"upload_key": assignment.upload_key, "partition": "train", "shard": 0, "offset": 0,
              "shape": [512, 512], "dtype": "float32", **{k: copy.deepcopy(v) for k, v in row.items()
                                                        if k not in {"source_id", "canvas"}}}
    kwargs = {"head_order": ["Y_pcgr_core"], "shard_size": 2}
    packed = {0: np.zeros((1, 512, 512), np.float32)}
    assert tt.compare([row], [target], packed, SECRET, **kwargs)["typed_geometry_state_and_nullability_equal"]
    target["boxes"][0][0] = 0.0
    with pytest.raises(PermissionError, match="bits differ"):
        tt.compare([row], [target], packed, SECRET, **kwargs)


@pytest.mark.parametrize("captured", [2], indirect=True)
def test_source_same_bytes_hardlink_replacement_cannot_invalidate_distinct_copy_claim(captured, monkeypatch):
    graph = json.loads(captured["source"]["graph_path"].read_bytes())
    originals = [Path(node["path"]).parent / "canvases.npy"
                 for node in graph["artifacts"] if node["role"] == "s02_unit"]
    copies = [Path(entry["file"]["path"]) for entry in captured["document"]["shards"]]
    matching = next((original, target) for original in originals for target in copies
                    if original.read_bytes() == target.read_bytes())
    original, target = matching
    publish = ac._publish_new
    def replaced(out, report, verify):
        original.unlink()
        original.hardlink_to(target)
        assert original.stat().st_ino == target.stat().st_ino
        # Source receipt hashes and target inode are unchanged: only the final
        # fresh source/copy disjointness check can reject this replacement.
        return publish(out, report, verify)
    monkeypatch.setattr(ac, "_publish_new", replaced)
    with pytest.raises(ac.ComponentInspectionError, match="alias"):
        run(captured)
    assert not captured["out"].exists()


def test_descriptor_v2_binds_compared_actual_shards_heads_and_folds(captured):
    result = run(captured)
    generated = result["canvas_descriptor"]
    content = generated["content"]
    source = json.loads(captured["source"]["candidate"].read_bytes())
    assert set(content) == {"schema", "dataset", "canvas", "dtype", "heads", "shards",
                            "fold_manifest_sha256", "fold_status", "train_rows_table_schema"}
    assert content["schema"] == "cxr_audit.padchest_canvases/2"
    assert content["train_rows_table_schema"] == tt.TABLE_SCHEMA
    assert content["heads"] == source["head_order"]
    assert content["fold_manifest_sha256"] == source["fold_manifest_sha256"]
    assert content["fold_status"] == "PROVISIONAL_UNTIL_SAVED_V3_COMPARISON"
    assert content["dataset"] == "padchest_gr" and content["canvas"] == 512 and content["dtype"] == "float32"
    payload = (json.dumps(content, sort_keys=True, indent=2) + "\n").encode("utf-8")
    assert generated["sha256"] == hashlib.sha256(payload).hexdigest()
    assert generated["bytes"] == len(payload) and b"\r" not in payload
    assert generated["accepted"] is False
    assert generated["path_scope"] == "content_addressed_destination_plan_only"
    assert len(content["shards"]) == result["shards_compared"]
    for shard, entry in zip(content["shards"], sorted(captured["document"]["shards"], key=lambda x: x["index"]), strict=True):
        path = Path(entry["file"]["path"])
        actual = np.load(path, allow_pickle=False)
        digest = sha256_file(path)
        assert shard == {"path": f"padchest_gr/train/{digest}.npy",
                         "partition": "train", "n": actual.shape[0], "bytes": path.stat().st_size, "sha256": digest}
    assert sum(shard["n"] for shard in content["shards"]) == result["rows_compared"]
    assert result["complete_frozen_heads_verified"] is False
    assert result["shared_acceptance_receipt_written"] is False


@pytest.mark.parametrize("schema,table_schema", [
    ("cxr_audit.training_copy_capture/3", tt.TABLE_SCHEMA),
    (ci.CAPTURE_SCHEMA, "cxr_audit.transport_table/1"),
    (ci.CAPTURE_SCHEMA, "cxr_audit.transport_table/unknown"),
])
def test_descriptor_version_mismatch_precedes_all_payload_io(tmp_path, monkeypatch, schema, table_schema):
    path = tmp_path / "capture.json"
    path.write_text(json.dumps({"schema": schema, "table_schema": table_schema, "scope": "padchest_gr/train",
                                **{key: None for key in ("source_graph", "numeric_receipt", "head_order",
                                                        "shard_size", "copy_root", "table", "shards")}}))
    def forbidden(*args, **kwargs):
        raise AssertionError("version mismatch accessed payload")
    monkeypatch.setattr(ci, "_ref", forbidden)
    with pytest.raises(ac.ComponentInspectionError, match="explicit v2"):
        ci.inspect_training_copy(descriptor=path, key_path=tmp_path / "missing-key.bin",
                                 out=tmp_path / "training_copy_inspection.json", code_execution=None)
    assert not (tmp_path / "training_copy_inspection.json").exists()


def test_standalone_descriptor_is_exact_embedded_canonical_bytes(captured):
    target = captured["out"].parent / "canvas_descriptor.json"
    result = ci.inspect_training_copy(descriptor=captured["path"], key_path=captured["key"], out=captured["out"],
                                      code_execution=captured["source"]["execution"], descriptor_out=target)
    embedded = result["canvas_descriptor"]
    raw = target.read_bytes()
    assert raw == (json.dumps(embedded["content"], sort_keys=True, indent=2) + "\n").encode("utf-8")
    assert len(raw) == embedded["bytes"] and hashlib.sha256(raw).hexdigest() == embedded["sha256"]
    assert result["standalone_descriptor_written"] and embedded["accepted"] is False
    assert result["shared_acceptance_receipt_written"] is False
    assert result["complete_frozen_heads_verified"] is False


def test_existing_standalone_refuses_before_payload_io(tmp_path, monkeypatch):
    target = tmp_path / "canvas_descriptor.json"
    target.write_bytes(b"preserved old component")
    def forbidden(*args, **kwargs):
        raise AssertionError("existing output accessed payload")
    monkeypatch.setattr(ci.cs._Inputs, "capture", forbidden)
    with pytest.raises(ac.ComponentInspectionError, match="new and distinct"):
        ci.inspect_training_copy(descriptor=tmp_path / "capture.json", key_path=tmp_path / "key.bin",
                                 out=tmp_path / "training_copy_inspection.json", code_execution=None,
                                 descriptor_out=target)
    assert target.read_bytes() == b"preserved old component"


def test_standalone_cannot_publish_inside_immutable_candidate(captured):
    target = captured["source"]["candidate"].parent / "canvas_descriptor.json"
    with pytest.raises(ac.ComponentInspectionError, match="immutable input"):
        ci.inspect_training_copy(descriptor=captured["path"], key_path=captured["key"], out=captured["out"],
                                 code_execution=captured["source"]["execution"], descriptor_out=target)
    assert not target.exists() and not captured["out"].exists()


def test_pair_failure_retains_component_without_claiming_inspection(captured, monkeypatch):
    target = captured["out"].parent / "canvas_descriptor.json"
    publish = ac._publish_new
    def interrupted(path, report, verify):
        if path == captured["out"]:
            raise ac.ComponentInspectionError("synthetic report publication interruption")
        return publish(path, report, verify)
    monkeypatch.setattr(ac, "_publish_new", interrupted)
    with pytest.raises(ac.ComponentInspectionError, match="interruption"):
        ci.inspect_training_copy(descriptor=captured["path"], key_path=captured["key"], out=captured["out"],
                                 code_execution=captured["source"]["execution"], descriptor_out=target)
    before = target.read_bytes()
    assert not captured["out"].exists()
    with pytest.raises(ac.ComponentInspectionError, match="new and distinct"):
        ci.inspect_training_copy(descriptor=captured["path"], key_path=captured["key"], out=captured["out"],
                                 code_execution=captured["source"]["execution"], descriptor_out=target)
    assert target.read_bytes() == before
