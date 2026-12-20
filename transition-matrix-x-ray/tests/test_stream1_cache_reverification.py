"""Actual synthetic cache/PNG rerendering; no shared or study data."""
import json
from pathlib import Path

import numpy as np
import pytest
from test_stream1_padchest_canvas import fixture, update_image

from cxr_audit import cli
from cxr_audit.data import cache_verification as cv
from cxr_audit.data import padchest_canvas as pc
from cxr_audit.data.padchest_gr import BindingError
from cxr_audit.provenance import stage_start
from cxr_audit.provenance.hashing import sha256_file, sha256_json


@pytest.fixture
def checkout(monkeypatch):
    state = {"commit": "a" * 40, "dirty": False}
    monkeypatch.setattr(stage_start, "git_state", lambda *args: dict(state))
    return state


def build(tmp_path, *, count=24, constant=False, **options):
    args, records, manifest = fixture(tmp_path, count)
    if constant:
        update_image(args, records, manifest, np.ones((19, 13), dtype=np.uint16))
    pc.canvas_cache(dataset="padchest_gr", run_id="producer", **args, shard_size=7, workers=1, **options)
    return args


def verify(args, **options):
    defaults = {"dataset": "padchest_gr", "run_id": "verifier", "partition": "train",
                "source_manifest": args["source_manifest"], "data_root": args["data_root"],
                "verify_cache": args["out"], "out": args["out"].parent / "verification.json"}
    defaults.update(options)
    return cv.canvas_cache(**defaults)


def originals(args):
    return {p: (sha256_file(p), p.stat().st_mtime_ns) for root in
            (args["out"], args["source_manifest"].parent, args["data_root"]) for p in root.rglob("*") if p.is_file()}


def relink(root, index=0):
    """Close all metadata hashes after a synthetic forgery, keeping old evidence."""
    folder = root / f"shard-{index:06d}"
    receipt_path = folder / "receipt.json"
    receipt = json.loads(receipt_path.read_text())
    receipt["files"] = {name: sha256_file(folder / name) for name in receipt["files"]}
    receipt_path.write_text(json.dumps(receipt))
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["units"][index]["receipt_sha256"] = sha256_file(receipt_path)
    old_session = root / manifest["execution_receipt"]["path"]
    session = json.loads(old_session.read_text())
    session["units"] = manifest["units"]
    new_session = "executions/" + sha256_json(session) + ".json"
    (root / new_session).write_text(json.dumps(session))
    manifest["execution_receipt"] = {"path": new_session, "sha256": sha256_file(root / new_session)}
    manifest_path.write_text(json.dumps(manifest))


def test_actual_numeric_component_preserves_all_inputs(tmp_path, checkout):
    args = build(tmp_path, constant=True)
    before = originals(args)
    result = verify(args)
    assert originals(args) == before
    assert result["cache_equality_checked"] == 20 and result["numeric_cache_checks_passed"] is True
    assert result["exclusion_causes_recomputed"] == result["excluded"] == 1
    assert result["included"] == 23 and result["source_rows"] == 24
    assert result["status"] == "RECOMPUTED_NUMERIC_MATCH"
    assert result["comparison_scope"] == "first_twenty_retained_in_source_order"
    assert result["whole_cache_pixel_equality_verified"] is False
    for key in ("analysis_eligible", "upload_authorized", "real_input_admission", "original_source_authenticated",
                "manual_QC_verified", "producer_code_identity_authenticated", "full_stage_provenance_verified"):
        assert result[key] is False
    text = (tmp_path / "verification.json").read_text()
    assert "private-synthetic" not in text and str(args["data_root"]) not in text
    assert json.loads(text) == result
    with pytest.raises(PermissionError):
        verify(args)
    assert originals(args) == before


@pytest.mark.parametrize("kind", ["pixels", "geometry", "exclusion"])
def test_relinked_numeric_or_qc_forgery_refuses_without_rewriting(tmp_path, checkout, kind):
    args = build(tmp_path, constant=kind == "exclusion")
    folder = args["out"] / "shard-000000"
    if kind == "pixels":
        path = folder / "canvases.npy"
        array = np.load(path, allow_pickle=False)
        array[0, 100, 100] = np.float32(0.375)
        np.save(path, array, allow_pickle=False)
    elif kind == "geometry":
        import pyarrow as pa
        import pyarrow.parquet as pq
        path = folder / "geometry.parquet"
        table = pq.read_table(path)
        rows = table.to_pylist()
        rows[0]["p_hi"] += 1.0
        pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), path)
    else:
        path = folder / "receipt.json"
        receipt = json.loads(path.read_text())
        receipt["excluded"][0]["reason"] = "DECODE_FAILURE"
        path.write_text(json.dumps(receipt))
    relink(args["out"])
    before = originals(args)
    with pytest.raises(PermissionError, match="equality failed|exclusion differs"):
        verify(args)
    assert originals(args) == before and not (tmp_path / "verification.json").exists()


def test_small_cache_cannot_claim_twenty_comparisons(tmp_path, checkout):
    args = build(tmp_path, count=19)
    with pytest.raises(BindingError, match="twenty"):
        verify(args)
    assert not (tmp_path / "verification.json").exists()


def test_partial_cache_refuses_before_image_access(tmp_path, checkout, monkeypatch):
    args = build(tmp_path, max_shards=1)
    monkeypatch.setattr(pc, "_render", lambda *a: pytest.fail("Image opened from partial cache"))
    with pytest.raises(BindingError, match="partial"):
        verify(args)


def test_source_image_drift_during_rerender_refuses(tmp_path, checkout, monkeypatch):
    args = build(tmp_path)
    original = pc._render
    once = False

    def change(record, root):
        nonlocal once
        result = original(record, root)
        if not once:
            once = True
            path = root / record["source_refs"][0]["path"]
            path.write_bytes(path.read_bytes() + b"retained synthetic drift")
        return result

    monkeypatch.setattr(pc, "_render", change)
    with pytest.raises(PermissionError):
        verify(args)
    assert not (tmp_path / "verification.json").exists()


def test_dirty_execution_refuses_before_source_read(tmp_path, checkout, monkeypatch):
    checkout["dirty"] = True
    monkeypatch.setattr(Path, "read_bytes", lambda *a: pytest.fail("Read input before clean-code gate"))
    with pytest.raises(PermissionError, match="clean checkout"):
        cv.canvas_cache(dataset="padchest_gr", run_id="verify", partition="train", source_manifest=tmp_path / "absent",
                        data_root=tmp_path / "images", verify_cache=tmp_path / "cache", out=tmp_path / "out.json")


@pytest.mark.parametrize("partition", ["validation_select", "validation_gate", "test"])
def test_sealed_partition_refuses_before_code_or_payload(tmp_path, monkeypatch, partition):
    monkeypatch.setattr(cv, "require_clean_checkout", lambda: pytest.fail("Unnecessary code gate after sealed request"))
    with pytest.raises(BindingError, match="training"):
        cv.canvas_cache(dataset="padchest_gr", partition=partition, verify_cache=tmp_path / "absent")


def test_single_s02_cli_publishes_only_aggregate_receipt(tmp_path, checkout, capsys):
    args = build(tmp_path)
    assert cli.main(["S02", "--dataset", "padchest_gr", "--run-id", "verify", "--source-manifest",
                     str(args["source_manifest"]), "--data-root", str(args["data_root"]), "--verify-cache",
                     str(args["out"]), "--out", str(tmp_path / "verification.json")]) == 0
    text = capsys.readouterr().out
    assert "RECOMPUTED_NUMERIC_MATCH" in text and "private-synthetic" not in text


def test_chexpert_construction_delegates_unchanged(monkeypatch):
    calls = []
    monkeypatch.setattr(pc, "canvas_cache", lambda **kw: calls.append(kw) or {"delegated": True})
    assert cv.canvas_cache(dataset="chexpert", workers=7, verify_cache=None) == {"delegated": True}
    assert calls == [{"dataset": "chexpert", "workers": 7}]


@pytest.mark.parametrize("kind", ["wrong_stage", "bad_run", "bad_commit", "untyped"])
def test_direct_library_requires_s02_identity_before_any_input(tmp_path, monkeypatch, kind):
    values = {"stage": "S02", "run_id": "verify", "code_commit": "a" * 40}
    if kind == "wrong_stage":
        values["stage"] = "S01"
    elif kind == "bad_run":
        values["run_id"] = "../private"
    elif kind == "bad_commit":
        values["code_commit"] = "unknown"
    execution = None if kind == "untyped" else stage_start.CodeExecution(**values)
    monkeypatch.setattr(Path, "read_bytes", lambda *a: pytest.fail("Input opened before identity refusal"))
    with pytest.raises(BindingError, match="typed S02"):
        cv.reverify_cache(source_manifest=tmp_path / "absent", data_root=tmp_path / "images",
                          cache_root=tmp_path / "cache", out=tmp_path / "out.json", execution=execution)


def test_unpinned_normalized_ledger_refuses_before_ledger_read(tmp_path, checkout, monkeypatch):
    args = build(tmp_path)
    manifest = json.loads(args["source_manifest"].read_text())
    manifest["files"][pc.NORMALIZED] = None
    args["source_manifest"].write_text(json.dumps(manifest))
    read = Path.read_bytes

    def guarded(path):
        if path.name == pc.NORMALIZED:
            pytest.fail("Unpinned normalized ledger was read")
        return read(path)

    monkeypatch.setattr(Path, "read_bytes", guarded)
    with pytest.raises(BindingError, match="hash is missing"):
        verify(args)


@pytest.mark.parametrize("entry", ["library", "cli"])
def test_os_permission_error_never_discloses_source_path(tmp_path, checkout, monkeypatch, capsys, entry):
    import errno
    args = build(tmp_path)
    secret_path = str(args["data_root"] / "private-synthetic-000.png")

    def denied(*a):
        raise PermissionError(errno.EACCES, "synthetic OS denial", secret_path)

    monkeypatch.setattr(cv, "_capture_image", denied)
    if entry == "library":
        with pytest.raises(BindingError) as caught:
            verify(args)
        assert secret_path not in str(caught.value) and "private-synthetic" not in str(caught.value)
    else:
        assert cli.main(["S02", "--dataset", "padchest_gr", "--run-id", "verify", "--source-manifest",
                         str(args["source_manifest"]), "--data-root", str(args["data_root"]), "--verify-cache",
                         str(args["out"]), "--out", str(tmp_path / "verification.json")]) == 4
        captured = capsys.readouterr()
        assert "private-synthetic" not in captured.err + captured.out and secret_path not in captured.err + captured.out
        assert "S02 numeric reverification refused" in captured.err
    assert not (tmp_path / "verification.json").exists()
