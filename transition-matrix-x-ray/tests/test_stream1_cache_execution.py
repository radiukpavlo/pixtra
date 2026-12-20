"""Synthetic S02 code identity and preserved resume/publication evidence."""
import json
from datetime import datetime
from pathlib import Path

import pytest
from test_stream1_padchest_canvas import fixture

from cxr_audit.data import padchest_canvas as cache
from cxr_audit.data.padchest_gr import BindingError
from cxr_audit.provenance import stage_start
from cxr_audit.provenance.hashing import sha256_file


@pytest.fixture
def checkout(monkeypatch):
    state = {"commit": "a" * 40, "dirty": False, "branch": "PRIVATE_SYNTHETIC_BRANCH"}
    monkeypatch.setattr(stage_start, "git_state", lambda *args: dict(state))
    return state


def run(args, **options):
    return cache.canvas_cache(dataset="padchest_gr", run_id="synthetic-s02", **args, **options)


def test_complete_cache_binds_execution_and_each_unit(tmp_path, checkout):
    args, _, _ = fixture(tmp_path, 3)
    report = run(args, shard_size=2)
    identity = json.loads((args["out"] / "identity.json").read_text())
    assert identity["code_binding"] == {"stage": "S02", "run_id": "synthetic-s02", "code_commit": "a" * 40, "dirty": False}
    entry = report["execution_receipt"]
    path = args["out"] / entry["path"]
    assert sha256_file(path) == entry["sha256"]
    session = json.loads(path.read_text())
    assert session["code_execution"] == report["code_execution"]
    assert session["cache_identity_sha256"] == report["identity_sha256"]
    assert session["units"] == report["units"]
    for unit in report["units"]:
        receipt = json.loads((args["out"] / unit["directory"] / "receipt.json").read_text())
        record = receipt["code_execution"]
        assert record["code_commit"] == "a" * 40 and record["dirty"] is False
        assert record["stage"] == "S02" and record["run_id"] == "synthetic-s02"
        assert record["scope"] == "code_identity_only"
        assert datetime.fromisoformat(record["started_utc"]) <= datetime.fromisoformat(record["recorded_utc"])
    assert "PRIVATE_SYNTHETIC_BRANCH" not in json.dumps(report)
    assert "full_stage_provenance" in report["pending_checks"]
    assert report["analysis_eligible"] is False and report["upload_authorized"] is False


def test_resumes_preserve_shards_and_prior_invocation_records(tmp_path, checkout):
    args, _, _ = fixture(tmp_path, 3)
    first = run(args, shard_size=2, max_shards=1)
    shard = args["out"] / "shard-000000" / "receipt.json"
    original = shard.read_bytes(), shard.stat().st_mtime_ns
    first_record = args["out"] / first["execution_receipt"]["path"]
    prior = first_record.read_bytes(), first_record.stat().st_mtime_ns
    second = run(args, shard_size=2)
    third = run(args, shard_size=2)
    assert (shard.read_bytes(), shard.stat().st_mtime_ns) == original
    assert (first_record.read_bytes(), first_record.stat().st_mtime_ns) == prior
    assert len({item["execution_receipt"]["path"] for item in (first, second, third)}) == 3
    assert len(list((args["out"] / "executions").glob("*.json"))) == 3
    assert first["status"] == "PARTIAL" and second["status"] == third["status"] == "BUILT_NOT_YET_ANALYSIS_ELIGIBLE"


@pytest.mark.parametrize("change", ["commit", "run_id", "kernel"])
def test_resume_cannot_change_execution_binding(tmp_path, checkout, monkeypatch, change):
    args, _, _ = fixture(tmp_path, 2)
    if change == "kernel":
        cache.build_padchest_cache(**args, shard_size=1, max_shards=1)
    else:
        run(args, shard_size=1, max_shards=1)
    before = {p.relative_to(args["out"]).as_posix(): p.read_bytes() for p in args["out"].rglob("*") if p.is_file()}
    if change == "commit":
        checkout["commit"] = "b" * 40
    monkeypatch.setattr(cache, "_write_unit", lambda *args, **kwargs: pytest.fail("Shard accessed before code-binding refusal"))
    with pytest.raises(BindingError, match="identity changed"):
        cache.canvas_cache(dataset="padchest_gr", run_id="other-run" if change == "run_id" else "synthetic-s02", **args, shard_size=1)
    assert {p.relative_to(args["out"]).as_posix(): p.read_bytes() for p in args["out"].rglob("*") if p.is_file()} == before


@pytest.mark.parametrize("moment", ["read", "render", "unit_publication", "report_publication"])
@pytest.mark.parametrize("change", ["commit", "dirty", "unknown"])
def test_mid_invocation_code_drift_preserves_output_without_publishing_report(tmp_path, checkout, monkeypatch, moment, change):
    args, _, _ = fixture(tmp_path, 2)
    previous = None
    if moment == "report_publication":
        run(args, shard_size=1, max_shards=1)
        previous = (args["out"] / "manifest.json").read_bytes()

    def mutate():
        checkout.update({"commit": "b" * 40} if change == "commit" else
                        {"dirty": True} if change == "dirty" else {"commit": "unknown"})

    if moment in {"read", "render"}:
        name = "_records" if moment == "read" else "_render"
        original = getattr(cache, name)

        def alter(*args, **kwargs):
            result = original(*args, **kwargs)
            mutate()
            return result

        monkeypatch.setattr(cache, name, alter)
    else:
        original = cache.write_json_atomic

        def alter(path, record):
            result = original(path, record)
            if (moment == "unit_publication" and path.name == "receipt.json"
                    or moment == "report_publication" and path.parent.name == "executions"):
                mutate()
            return result

        monkeypatch.setattr(cache, "write_json_atomic", alter)
    with pytest.raises(PermissionError) as error:
        run(args, shard_size=1)
    assert "PRIVATE_SYNTHETIC_BRANCH" not in str(error.value)
    if moment == "read":
        assert not args["out"].exists()
    elif moment in {"render", "unit_publication"}:
        assert list(args["out"].glob(".shard-*.pending-*"))
        assert not list(args["out"].glob("shard-*"))
    report = args["out"] / "manifest.json"
    assert report.read_bytes() == previous if previous is not None else not report.exists()


@pytest.mark.parametrize("change", ["commit", "missing", "dirty", "scope", "naive_time", "reversed_time"])
def test_resume_refuses_corrupt_execution_record_before_shard_payloads(tmp_path, checkout, monkeypatch, change):
    args, _, _ = fixture(tmp_path, 1)
    run(args)
    path = args["out"] / "shard-000000" / "receipt.json"
    receipt = json.loads(path.read_text())
    record = receipt["code_execution"]
    if change == "missing":
        del receipt["code_execution"]
    elif change == "commit":
        record["code_commit"] = "b" * 40
    elif change == "dirty":
        record["dirty"] = 0
    elif change == "scope":
        record["scope"] = "completed_stage"
    elif change == "naive_time":
        record["started_utc"] = "2026-01-01T00:00:00"
    else:
        record["started_utc"], record["recorded_utc"] = "2026-01-02T00:00:00Z", "2026-01-01T00:00:00Z"
    path.write_text(json.dumps(receipt))
    before = path.read_bytes()
    original = cache.sha256_file

    def no_shard_payload(path):
        assert Path(path).name not in {"canvases.npy", "rows.csv", "geometry.parquet"}, "Shard payload accessed before execution check"
        return original(path)

    monkeypatch.setattr(cache, "sha256_file", no_shard_payload)
    with pytest.raises(BindingError, match="code execution"):
        run(args)
    assert path.read_bytes() == before


@pytest.mark.parametrize("run_id", [None, "", "../bad", "line\nbreak"])
def test_run_identifier_required_before_input_access(tmp_path, checkout, monkeypatch, run_id):
    monkeypatch.setattr(cache, "build_padchest_cache", lambda **kwargs: pytest.fail("Kernel reached without run identity"))
    with pytest.raises(BindingError, match="run identifier"):
        cache.canvas_cache(dataset="padchest_gr", run_id=run_id, source_manifest="absent", out=tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_direct_kernel_cannot_invent_execution_evidence(tmp_path):
    args, _, _ = fixture(tmp_path, 1)
    report = cache.build_padchest_cache(**args)
    assert report["code_execution"] is None and report["execution_receipt"] is None
    assert json.loads((args["out"] / "identity.json").read_text())["code_binding"] is None
    assert json.loads((args["out"] / "shard-000000" / "receipt.json").read_text())["code_execution"] is None
    assert not (args["out"] / "executions").exists()
    assert "full_stage_provenance" in report["pending_checks"]
