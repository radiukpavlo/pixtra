"""Synthetic-only S03 allowlist, file-integrity and upload-hold controls."""
import hashlib
import io
import struct

import numpy as np
import pandas as pd
import pytest

from cxr_audit.cloud.allowlist import CloudPolicyError
from cxr_audit.cloud.staging import build_dry_run, cloud_stage, pseudonymous_key

RATES = {"date": "2026-10-14", "volume_usd_per_gib_month": 0.09}


def item(path, *, dataset="padchest_gr", partition="train", kind="canvas"):
    return {"dataset": dataset, "partition": partition, "kind": kind, "path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size}


def test_trunks_last_and_storage_projection(tmp_path):
    canvas = tmp_path / "canvas.npy"
    np.save(canvas, np.zeros((1, 512, 512), dtype=np.float32))
    trunk = tmp_path / "trunk.pt"
    trunk.write_bytes(b"synthetic-trunk-placeholder")
    weight = item(trunk, dataset="pretrained_trunk", partition="chexpert_s05", kind="weights")
    evidence = [{"status": "completed_and_verified", "fit_id": "convnext_tiny_seed17",
                 "trunk": {"sha256": weight["sha256"]}, "archive": {"path": "/archive/trunk.pt"}}]
    report = build_dry_run([weight, item(canvas)], destination="modal", run_root=tmp_path,
                           rates=RATES, completion_evidence=evidence)
    assert report["uploads_performed"] == 0
    assert [row["dataset"] for row in report["files"]] == ["padchest_gr", "pretrained_trunk"]
    assert report["files"][-1]["destination"] == "modal://radiukp/cxr/cxr-canvases/pretrained_trunks/convnext_tiny_seed17/trunk.pt"
    assert report["storage_projection"]["modal_projected_usd"] == pytest.approx(report["total_bytes"] / 2**30 * 0.09)
    assert str(tmp_path) not in str(report)


def test_validation_keys_only_and_no_hidden_labels(tmp_path, monkeypatch):
    # This payload test assumes the separately tested freeze-chain check succeeds.
    from cxr_audit.cloud import staging
    monkeypatch.setattr(staging, "require_partition_access", lambda *a, **kw: ())
    path = tmp_path / "keys.csv"
    table = pd.DataFrame({"upload_key": ["a" * 64], "partition": ["validation_select"], "offset": [0]})
    table.to_csv(path, index=False)
    report = build_dry_run([item(path, partition="validation_select", kind="manifest")],
                           destination="modal", run_root=tmp_path, rates=RATES)
    assert report["file_count"] == 1
    assert report["storage_projection"]["modal_projected_usd"] > 0
    table["labels"] = "[1]"
    table.to_csv(path, index=False)
    with pytest.raises(CloudPolicyError):
        build_dry_run([item(path, partition="validation_select", kind="manifest")],
                      destination="modal", run_root=tmp_path, rates=RATES)


def test_integrity_and_sealed_partition_refusal(tmp_path):
    path = tmp_path / "canvas.npy"
    path.write_bytes(b"synthetic")
    good = item(path)
    path.write_bytes(b"changed")
    with pytest.raises(CloudPolicyError):
        build_dry_run([good], destination="modal", run_root=tmp_path, rates=RATES)
    with pytest.raises(CloudPolicyError):
        build_dry_run([item(path, partition="test")], destination="modal", run_root=tmp_path, rates=RATES)
    with pytest.raises(CloudPolicyError):
        build_dry_run([item(path, dataset="chexpert")], destination="modal", run_root=tmp_path, rates=RATES)


def test_upload_hold_checks_before_any_manifest_read():
    with pytest.raises(PermissionError, match="HG-9"):
        cloud_stage(run_id="synthetic", manifest="does-not-exist", destination="modal")


def test_hmac_is_secret_bound_and_not_plain_hash():
    a = pseudonymous_key("synthetic-key", b"a" * 32)
    assert len(a) == 64 and a == pseudonymous_key("synthetic-key", b"a" * 32)
    assert a != pseudonymous_key("synthetic-key", b"b" * 32)
    assert a != hashlib.sha256(b"synthetic-key").hexdigest()
    with pytest.raises(ValueError):
        pseudonymous_key("synthetic-key", b"too-short")


@pytest.mark.parametrize("payload", [np.zeros((1, 512, 512), dtype=np.uint16),
                                     np.full((1, 512, 512), np.nan, dtype=np.float32),
                                     np.full((1, 512, 512), 2, dtype=np.float32),
                                     np.zeros((512, 512), dtype=np.float32)])
def test_canvas_schema_rejects_wrong_type_shape_range_and_nonfinite(tmp_path, payload):
    path = tmp_path / "canvas.npy"
    np.save(path, payload)
    with pytest.raises(CloudPolicyError, match="Canvas payload"):
        build_dry_run([item(path)], destination="modal", run_root=tmp_path, rates=RATES)


def test_canvas_rejects_trailing_hidden_payload(tmp_path):
    path = tmp_path / "canvas.npy"
    np.save(path, np.zeros((1, 512, 512), dtype=np.float32))
    with path.open("ab") as handle:
        handle.write(b"hidden labels")
    with pytest.raises(CloudPolicyError, match="Canvas payload"):
        build_dry_run([item(path)], destination="modal", run_root=tmp_path, rates=RATES)


@pytest.mark.parametrize("field,value", [("offset", "patient text"), ("labels", '["report text"]'),
                                          ("label_mask", "[1,1]"), ("outer_fold", 5)])
def test_table_rejects_hidden_text_and_invalid_shape(tmp_path, field, value):
    path = tmp_path / "labels.csv"
    row = {"upload_key": "a" * 64, "partition": "train", "offset": 0,
           "labels": "[1]", "label_mask": "[1]", "outer_fold": 0}
    row[field] = value
    pd.DataFrame([row]).to_csv(path, index=False)
    with pytest.raises(CloudPolicyError):
        build_dry_run([item(path, kind="labels")], destination="modal", run_root=tmp_path, rates=RATES)


def test_malformed_trunk_evidence_fails_closed(tmp_path):
    path = tmp_path / "trunk.safetensors"
    path.write_bytes(b"synthetic")
    weight = item(path, dataset="pretrained_trunk", partition="chexpert_s05", kind="weights")
    with pytest.raises(CloudPolicyError):
        build_dry_run([weight], destination="modal", run_root=tmp_path, rates=RATES,
                      completion_evidence=[{"fit_id": "convnext_tiny_seed17", "status": "completed_and_verified"}])
    evidence = [{"fit_id": "convnext_tiny_seed17", "status": "completed_and_verified",
                 "trunk": {"sha256": weight["sha256"]}, "archive": {"path": "/archive/trunk.pt"}}]
    with pytest.raises(CloudPolicyError, match=".pt"):
        build_dry_run([weight], destination="modal", run_root=tmp_path, rates=RATES, completion_evidence=evidence)
    with pytest.raises(CloudPolicyError):
        build_dry_run([weight], destination="colab_drive", run_root=tmp_path, rates=RATES)


def test_dry_run_refuses_sealed_validation_before_payload_open(tmp_path, monkeypatch):
    from cxr_audit.cloud import staging
    from cxr_audit.provenance.gating import PartitionAccessError

    def forbidden_open(*args, **kwargs):
        pytest.fail("Sealed payload must not be opened or hashed")

    monkeypatch.setattr(staging, "require_local_file_matches", forbidden_open)
    row = {"dataset": "padchest_gr", "partition": "validation_select", "kind": "canvas",
           "path": str(tmp_path / "never-open.npy"), "sha256": "a" * 64, "bytes": 100}
    with pytest.raises(PartitionAccessError):
        build_dry_run([row], destination="modal", run_root=tmp_path, rates=RATES)


@pytest.fixture
def transport_fixture(tmp_path):
    canvas = tmp_path / "train.npy"
    np.save(canvas, np.zeros((2, 512, 512), dtype=np.float32))
    table = pd.DataFrame({"upload_key": ["a" * 64, "b" * 64], "partition": ["train", "train"],
                          "shard": [0, 0], "offset": [0, 1], "shape": ["[512,512]"] * 2,
                          "dtype": ["float32"] * 2, "outer_fold": [0, 1],
                          "labels": ["[0]", "[1]"], "label_mask": ["[1]"] * 2, "boxes": ["[]"] * 2})
    path = tmp_path / "transport.csv"
    table.to_csv(path, index=False)
    transport = {"schema": "cxr_audit.s03_transport/1", "head_order": ["Y_pcgr_core"],
                 "fold_status": "PROVISIONAL_UNTIL_SAVED_V3_COMPARISON", "fold_manifest_sha256": "f" * 64,
                 "shards": [{"partition": "train", "index": 0, "sha256": item(canvas)["sha256"]}]}
    return canvas, table, path, transport


def test_transport_binds_exact_rows_shards_and_heads(transport_fixture, tmp_path):
    canvas, _, path, transport = transport_fixture
    report = build_dry_run([item(canvas), item(path, kind="manifest")], destination="modal",
                           run_root=tmp_path, rates=RATES, transport=transport)
    assert report["transport_crosslinks"]["status"] == "STRUCTURE_VERIFIED_FOLD_BINDING_PENDING"
    assert report["transport_crosslinks"]["fold_binding_verified"] is False
    assert report["transport_crosslinks"]["rows"] == 2
    assert "transport descriptor and shard-offset crosslinks" not in report["preconditions_remaining"]
    assert "S01/S02 acceptance and source partition proof" in report["preconditions_remaining"]
    assert "a" * 64 not in str(report) and str(tmp_path) not in str(report)
    assert report["status"] == "DRAFT_HG9_BLOCKED" and report["uploads_performed"] == 0


@pytest.mark.parametrize("failure", ["duplicate_offset", "out_of_range", "missing_row", "wrong_shard", "head_width", "no_fold", "unbound_hash"])
def test_transport_refuses_broken_crosslinks(transport_fixture, tmp_path, failure):
    canvas, table, path, transport = transport_fixture
    if failure == "duplicate_offset": table.loc[1, "offset"] = 0
    if failure == "out_of_range": table.loc[1, "offset"] = 2
    if failure == "missing_row": table = table.iloc[:1]
    if failure == "wrong_shard": table.loc[1, "shard"] = 1
    if failure == "head_width": transport["head_order"].append("Y_aux_synthetic")
    if failure == "no_fold": table = table.drop(columns="outer_fold")
    if failure == "unbound_hash": transport["shards"][0]["sha256"] = "c" * 64
    table.to_csv(path, index=False)
    with pytest.raises(CloudPolicyError):
        build_dry_run([item(canvas), item(path, kind="manifest")], destination="modal",
                      run_root=tmp_path, rates=RATES, transport=transport)


def test_ragged_csv_cannot_hide_identifier_in_implicit_index(tmp_path):
    path = tmp_path / "keys.csv"
    path.write_text("upload_key,partition,offset\nsynthetic-private-id," + "a" * 64 + ",train,0\n")
    with pytest.raises(CloudPolicyError):
        build_dry_run([item(path, kind="manifest")], destination="modal", run_root=tmp_path, rates=RATES)


@pytest.mark.parametrize("hidden", ["index", "metadata"])
def test_parquet_cannot_hide_index_or_metadata(tmp_path, hidden):
    import pyarrow as pa
    import pyarrow.parquet as pq
    frame = pd.DataFrame({"upload_key": ["a" * 64], "partition": ["train"], "offset": [0]})
    path = tmp_path / "keys.parquet"
    if hidden == "index":
        frame.index = pd.Index(["synthetic-private-id"], name="StudyID")
        frame.to_parquet(path)
    else:
        table = pa.Table.from_pandas(frame, preserve_index=False).replace_schema_metadata({b"note": b"synthetic-private-text"})
        pq.write_table(table, path)
    with pytest.raises(CloudPolicyError):
        build_dry_run([item(path, kind="manifest")], destination="modal", run_root=tmp_path, rates=RATES)


def test_npy_header_comment_cannot_hide_payload(tmp_path):
    array = np.zeros((1, 512, 512), dtype=np.float32)
    handle = io.BytesIO()
    np.save(handle, array)
    raw = handle.getvalue()
    size = struct.unpack("<H", raw[8:10])[0]
    header = raw[10:10 + size].rstrip() + b" # synthetic-hidden-text\n"
    path = tmp_path / "hidden.npy"
    path.write_bytes(raw[:8] + struct.pack("<H", len(header)) + header + raw[10 + size:])
    with pytest.raises(CloudPolicyError):
        build_dry_run([item(path)], destination="modal", run_root=tmp_path, rates=RATES)


def test_clean_parquet_is_accepted_without_metadata(tmp_path):
    import pyarrow as pa
    path = tmp_path / "clean.parquet"
    table = pa.table({"upload_key": ["a" * 64], "partition": ["train"], "offset": pa.array([0], type=pa.int32())})
    from cxr_audit.cloud.staging import canonical_transfer_parquet
    path.write_bytes(canonical_transfer_parquet(table.to_pandas()))
    assert build_dry_run([item(path, kind="manifest")], destination="modal", run_root=tmp_path, rates=RATES)["file_count"] == 1


@pytest.mark.parametrize("labels,mask", [("[true]", "[1]"), ("[null]", "[0]"), ("[1]", "[0]")])
def test_label_contract_refuses_bool_null_and_nonzero_masked_values(tmp_path, labels, mask):
    path = tmp_path / "labels.csv"
    pd.DataFrame({"upload_key": ["a" * 64], "partition": ["train"], "labels": [labels], "label_mask": [mask]}).to_csv(path, index=False)
    with pytest.raises(CloudPolicyError):
        build_dry_run([item(path, kind="labels")], destination="modal", run_root=tmp_path, rates=RATES)


def test_validation_labels_need_marker_before_file_access(tmp_path):
    from cxr_audit.provenance.gating import PartitionAccessError
    row = {"dataset": "padchest_gr", "partition": "validation_select", "kind": "labels",
           "path": str(tmp_path / "never-open.csv"), "sha256": "a" * 64, "bytes": 100}
    with pytest.raises(PartitionAccessError):
        build_dry_run([row], destination="modal", run_root=tmp_path, rates=RATES)


def test_validation_labels_payload_after_verified_gate(tmp_path, monkeypatch):
    from cxr_audit.cloud import staging
    monkeypatch.setattr(staging, "require_partition_access", lambda *a, **kw: ())
    path = tmp_path / "labels.csv"
    pd.DataFrame({"upload_key": ["a" * 64], "partition": ["validation_select"], "labels": ["[0]"], "label_mask": ["[0]"]}).to_csv(path, index=False)
    assert build_dry_run([item(path, kind="labels", partition="validation_select")], destination="modal", run_root=tmp_path, rates=RATES)["file_count"] == 1


def test_transport_refuses_literal_fold_acceptance(transport_fixture, tmp_path):
    canvas, _, path, transport = transport_fixture
    transport["fold_status"] = "ACCEPTED_SAVED_V3_MATCH"
    with pytest.raises(CloudPolicyError, match="crosslinks"):
        build_dry_run([item(canvas), item(path, kind="manifest")], destination="modal", run_root=tmp_path, rates=RATES, transport=transport)


def test_generated_canvas_descriptor_is_hash_bound_and_reader_compatible(transport_fixture, tmp_path, monkeypatch):
    import json
    canvas, _, path, transport = transport_fixture
    report = build_dry_run([item(canvas), item(path, kind="manifest")], destination="modal",
                           run_root=tmp_path, rates=RATES, transport=transport)
    generated, = report["generated_files"]
    content, entry = generated["content"], generated["file"]
    payload = (json.dumps(content, sort_keys=True, indent=2) + "\n").encode()
    assert entry["bytes"] == len(payload) and entry["sha256"] == hashlib.sha256(payload).hexdigest()
    assert content["schema"] == "cxr_audit.padchest_canvases/1"
    assert content["heads"] == ["Y_pcgr_core"] and content["shards"][0]["n"] == 2
    assert content["shards"][0]["path"] == "padchest_gr/train/" + item(canvas)["sha256"] + ".npy"
    assert content["fold_manifest_sha256"] == "f" * 64
    assert entry in report["files"] and report["total_bytes"] == sum(f["bytes"] for f in report["files"])
    from cxr_audit.provenance import stage_start
    monkeypatch.setattr(stage_start, "git_state", lambda *a, **kw: {"commit": "a" * 40, "dirty": False})
    manifest = tmp_path / "package.json"
    manifest.write_text(json.dumps({"files": [item(canvas), item(path, kind="manifest")], "transport": transport}))
    output = tmp_path / "receipt.json"
    result = cloud_stage(run_id="synthetic", manifest=str(manifest), destination="modal", dry_run=True, out=str(output))
    assert result["uploads_performed"] == 0
    assert (tmp_path / ("canvas_manifest_" + entry["sha256"] + ".json")).read_bytes() == payload


def test_pinned_public_initializer_route_and_order(tmp_path, monkeypatch):
    from cxr_audit.cloud import staging
    canvas = tmp_path / "canvas.npy"
    np.save(canvas, np.zeros((1, 512, 512), dtype=np.float32))
    weights = tmp_path / "resnet50-synthetic.pth"
    weights.write_bytes(b"synthetic public initializer")
    row = item(weights, dataset="imagenet", partition="resnet50", kind="weights")
    model = {"file": weights.name, "bytes": row["bytes"], "sha256": row["sha256"]}
    original = staging.load_v4
    monkeypatch.setattr(staging, "load_v4", lambda name: {"backbones": {"resnet50": model}} if name == "models" else original(name))
    result = build_dry_run([row, item(canvas)], destination="modal", run_root=tmp_path, rates=RATES)
    assert [entry["dataset"] for entry in result["files"]] == ["padchest_gr", "imagenet"]
    assert result["files"][1]["destination"].endswith("/imagenet/resnet50/" + weights.name)
    assert result["uploads_performed"] == 0
    for field, invalid in (("sha256", "a" * 64), ("bytes", row["bytes"] + 1), ("path", str(tmp_path / "other.pth"))):
        with pytest.raises(CloudPolicyError, match="pinned ResNet50"):
            build_dry_run([{**row, field: invalid}], destination="modal", run_root=tmp_path, rates=RATES)
    with pytest.raises(CloudPolicyError, match="allowlist"):
        build_dry_run([{**row, "partition": "convnext_tiny"}], destination="modal", run_root=tmp_path, rates=RATES)


@pytest.mark.parametrize("collision", [False, True])
@pytest.mark.parametrize("validation_labels", [False, True])
def test_transport_keys_are_disjoint_between_partitions(transport_fixture, tmp_path, monkeypatch,
                                                        collision, validation_labels):
    from cxr_audit.cloud import staging
    # Only the synthetic payload join is under test. The real pre-read seal is tested separately.
    monkeypatch.setattr(staging, "require_partition_access", lambda *a, **kw: ())
    canvas, _, train_path, transport = transport_fixture
    validation_canvas = tmp_path / "validation.npy"
    np.save(validation_canvas, np.ones((1, 512, 512), dtype=np.float32))
    validation_key = ("a" if collision else "c") * 64
    validation = pd.DataFrame({"upload_key": [validation_key], "partition": ["validation_select"],
                               "shard": [1], "offset": [0], "shape": ["[512,512]"], "dtype": ["float32"]})
    validation_path = tmp_path / "validation.csv"
    validation.to_csv(validation_path, index=False)
    rows = [item(canvas), item(train_path, kind="manifest"),
            item(validation_canvas, partition="validation_select"),
            item(validation_path, partition="validation_select", kind="manifest")]
    transport["shards"].append({"partition": "validation_select", "index": 1,
                                 "sha256": rows[2]["sha256"]})
    if validation_labels:
        labels_path = tmp_path / "validation_labels.csv"
        pd.DataFrame({"upload_key": [validation_key], "partition": ["validation_select"],
                      "labels": ["[1]"], "label_mask": ["[1]"]}).to_csv(labels_path, index=False)
        rows.append(item(labels_path, partition="validation_select", kind="labels"))
    if collision:
        with pytest.raises(CloudPolicyError, match="crosslinks") as error:
            build_dry_run(rows, destination="modal", run_root=tmp_path, rates=RATES, transport=transport)
        assert isinstance(error.value.__cause__, CloudPolicyError)
        assert "cross-partition" in str(error.value.__cause__)
        assert validation_key not in str(error.value) and validation_key not in str(error.value.__cause__)
    else:
        report = build_dry_run(rows, destination="modal", run_root=tmp_path, rates=RATES, transport=transport)
        assert report["transport_crosslinks"]["rows"] == 3
        assert report["transport_crosslinks"]["partition_keys_disjoint"] is True
        assert report["status"] == "DRAFT_HG9_BLOCKED" and report["uploads_performed"] == 0
        assert "S01/S02 acceptance and source partition proof" in report["preconditions_remaining"]


@pytest.mark.parametrize("state", [{"commit": "a" * 40, "dirty": True},
                                    {"commit": "unknown", "dirty": False}])
def test_s03_unclean_code_refuses_before_manifest_read(tmp_path, monkeypatch, capsys, state):
    from pathlib import Path

    from cxr_audit import cli
    from cxr_audit.provenance import stage_start
    monkeypatch.setattr(stage_start, "git_state", lambda *a, **kw: state)
    def forbidden(*args, **kwargs):
        pytest.fail("S03 read a manifest before its code preflight")
    monkeypatch.setattr(Path, "read_text", forbidden)
    assert cli.main(["S03", "--run-id", "synthetic", "--dry-run", "--manifest", "absent.json",
                     "--destination", "modal", "--out", str(tmp_path / "report.json")]) == cli.EXIT_REFUSED
    output = capsys.readouterr()
    assert "SOP-05" in output.err and not output.out and not list(tmp_path.iterdir())


@pytest.mark.parametrize("changed_kind", ["canvas", "manifest", "trunk"])
@pytest.mark.parametrize("mutation", ["same_size", "truncate", "delete"])
def test_dry_run_refuses_files_changed_after_payload_checks(transport_fixture, tmp_path, monkeypatch,
                                                           changed_kind, mutation):
    from cxr_audit.cloud import staging
    canvas, _, manifest, transport = transport_fixture
    trunk = tmp_path / "trunk.pt"
    trunk.write_bytes(b"synthetic-trunk-placeholder")
    weight = item(trunk, dataset="pretrained_trunk", partition="chexpert_s05", kind="weights")
    evidence = [{"status": "completed_and_verified", "fit_id": "convnext_tiny_seed17",
                 "trunk": {"sha256": weight["sha256"]}, "archive": {"path": "/archive/trunk.pt"}}]
    rows = [item(canvas), item(manifest, kind="manifest"), weight]
    changed = {"canvas": canvas, "manifest": manifest, "trunk": trunk}[changed_kind]
    original_bytes = changed.read_bytes()
    original_check = staging._check_crosslinks
    mutated = None

    def change_after_validation(*args):
        nonlocal mutated
        result = original_check(*args)
        if mutation == "delete":
            changed.unlink()
        else:
            mutated = (original_bytes[:-1] if mutation == "truncate"
                       else original_bytes[:-1] + bytes([original_bytes[-1] ^ 1]))
            changed.write_bytes(mutated)
        return result

    monkeypatch.setattr(staging, "_check_crosslinks", change_after_validation)
    with pytest.raises(CloudPolicyError, match="changed during dry-run inspection") as error:
        build_dry_run(rows, destination="modal", run_root=tmp_path, rates=RATES,
                      completion_evidence=evidence, transport=transport)
    assert str(changed) not in str(error.value) and "a" * 64 not in str(error.value)
    if mutation == "delete":
        assert not changed.exists()
    else:
        assert changed.read_bytes() == mutated  # Do not restore or erase changed evidence.


def test_dry_run_rechecks_files_without_transport_descriptor(tmp_path, monkeypatch):
    from cxr_audit.cloud import staging
    canvas = tmp_path / "canvas.npy"
    np.save(canvas, np.zeros((1, 512, 512), dtype=np.float32))
    rows = [item(canvas)]
    original_check = staging._check_canvas

    def change_after_validation(value):
        result = original_check(value)
        np.save(canvas, np.ones((1, 512, 512), dtype=np.float32))
        return result

    monkeypatch.setattr(staging, "_check_canvas", change_after_validation)
    with pytest.raises(CloudPolicyError, match="changed during dry-run inspection"):
        build_dry_run(rows, destination="modal", run_root=tmp_path, rates=RATES)
    assert np.load(canvas).min() == 1


def test_s03_changed_input_writes_no_report_or_generated_descriptor(transport_fixture, tmp_path,
                                                                  monkeypatch, capsys):
    import json

    from cxr_audit import cli
    from cxr_audit.cloud import staging
    from cxr_audit.provenance import stage_start
    canvas, _, table, transport = transport_fixture
    manifest = tmp_path / "package.json"
    manifest.write_text(json.dumps({"files": [item(canvas), item(table, kind="manifest")],
                                    "transport": transport}))
    output = tmp_path / "receipt.json"
    original_check = staging._check_crosslinks

    def change_after_validation(*args):
        result = original_check(*args)
        np.save(canvas, np.ones((2, 512, 512), dtype=np.float32))
        return result

    monkeypatch.setattr(stage_start, "git_state", lambda *a, **kw: {"commit": "a" * 40, "dirty": False})
    monkeypatch.setattr(staging, "_check_crosslinks", change_after_validation)
    assert cli.main(["S03", "--run-id", "synthetic", "--dry-run", "--manifest", str(manifest),
                     "--destination", "modal", "--out", str(output)]) == cli.EXIT_REFUSED
    result = capsys.readouterr()
    assert not result.out and "changed during dry-run inspection" in result.err
    assert str(tmp_path) not in result.err and "a" * 64 not in result.err
    assert not output.exists() and not list(tmp_path.glob("canvas_manifest_*.json"))
    assert np.load(canvas).min() == 1


@pytest.mark.parametrize("hidden", ["partition_dictionary", "key_dictionary", "footer_gap"])
@pytest.mark.parametrize("store_schema", [False, True])
def test_parquet_rejects_unused_dictionary_and_footer_bytes(tmp_path, hidden, store_schema):
    import pyarrow as pa
    import pyarrow.parquet as pq

    columns = {"upload_key": pa.array(["a" * 64, "b" * 64]),
               "partition": pa.array(["train", "train"]),
               "offset": pa.array([0, 1], type=pa.int64())}
    field = "partition" if hidden == "partition_dictionary" else "upload_key"
    if hidden != "footer_gap":
        values = ["train", "SYNTHETIC_UNUSED_PRIVATE_TEXT"] if field == "partition" else ["a" * 64, "b" * 64, "SYNTHETIC_UNUSED_PRIVATE_TEXT"]
        indices = [0, 0] if field == "partition" else [0, 1]
        columns[field] = pa.DictionaryArray.from_arrays(pa.array(indices, type=pa.int8()), pa.array(values))
    path = tmp_path / "hidden.parquet"
    pq.write_table(pa.table(columns), path, store_schema=store_schema)
    if hidden == "footer_gap":
        raw = path.read_bytes()
        footer_size = struct.unpack("<I", raw[-8:-4])[0]
        start = len(raw) - 8 - footer_size
        path.write_bytes(raw[:start] + b"SYNTHETIC_UNUSED_PRIVATE_TEXT" + raw[start:])
    # All six payloads decode to the same permitted values. Complete byte
    # comparison must still refuse their unused dictionaries or footer gaps.
    assert pq.read_table(path).num_rows == 2
    before = path.read_bytes()
    with pytest.raises(CloudPolicyError):
        build_dry_run([item(path, kind="manifest")], destination="modal", run_root=tmp_path, rates=RATES)
    assert path.read_bytes() == before


def test_canonical_parquet_nested_labels_round_trip(transport_fixture, tmp_path):
    from cxr_audit.cloud.staging import canonical_transfer_parquet
    canvas, table, _, transport = transport_fixture
    path = tmp_path / "canonical.parquet"
    path.write_bytes(canonical_transfer_parquet(table))
    report = build_dry_run([item(canvas), item(path, kind="manifest")], destination="modal",
                           run_root=tmp_path, rates=RATES, transport=transport)
    assert report["transport_crosslinks"]["rows"] == 2
    assert report["transport_crosslinks"]["fold_binding_verified"] is False


def test_arbitrary_fold_hash_and_literal_cannot_bless_changed_assignments(transport_fixture, tmp_path):
    canvas, table, path, transport = transport_fixture
    table["outer_fold"] = 4
    table.to_csv(path, index=False)
    pending = build_dry_run([item(canvas), item(path, kind="manifest")], destination="modal",
                            run_root=tmp_path, rates=RATES, transport=transport)
    assert pending["transport_crosslinks"]["status"] == "STRUCTURE_VERIFIED_FOLD_BINDING_PENDING"
    assert "saved-v3 comparison and upload-key fold binding receipts" in pending["preconditions_remaining"]
    descriptor, = pending["generated_files"]
    assert descriptor["content"]["fold_status"] == "PROVISIONAL_UNTIL_SAVED_V3_COMPARISON"
    transport["fold_status"] = "ACCEPTED_SAVED_V3_MATCH"
    with pytest.raises(CloudPolicyError):
        build_dry_run([item(canvas), item(path, kind="manifest")], destination="modal",
                      run_root=tmp_path, rates=RATES, transport=transport)
