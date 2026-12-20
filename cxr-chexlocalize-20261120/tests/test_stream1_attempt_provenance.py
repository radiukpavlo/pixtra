"""Synthetic S01 attempt evidence; no completed stage or invented runtime authority."""
import json
import sys
from pathlib import Path

import pytest
import yaml
from test_stream1_padchest_adapter import release_fixture as source_release
from test_stream1_publication import inventory

from cxr_audit import cli
from cxr_audit.data import padchest_gr, padchest_tables
from cxr_audit.data.padchest_gr import BindingError
from cxr_audit.provenance import cohort_attempt, stage_start
from cxr_audit.provenance.hashing import sha256_file, sha256_json

release_fixture = source_release


@pytest.fixture
def options(release_fixture, tmp_path, monkeypatch):
    root, config, _ = release_fixture
    monkeypatch.setattr(stage_start, "git_state", lambda *args: {"commit": "a" * 40, "dirty": False})
    return {"run_id": "synthetic-attempt", "binding": config, "data_root": root, "out": tmp_path / "candidate"}


def attempts(options):
    return sorted(options["out"].with_name("candidate.execution").glob("*/stage_record.json"))


def test_success_is_blocked_candidate_with_exact_input_config_output_evidence(options):
    report = padchest_gr.cohort_build(**options)
    path, = attempts(options)
    record = json.loads(path.read_text())
    assert not path.parent.name.endswith(".partial")
    assert record["status"] == "blocked" and record["candidate_status"] == report["status"]
    assert record["analysis_eligible"] is False and record["full_stage_provenance"] is False
    assert record["pending_acceptance"] == report["pending_checks"]
    assert record["started_receipt_sha256"] == sha256_file(path.parent / "started.json")
    assert record["inputs_receipt_sha256"] == sha256_file(path.parent / "inputs.json")
    assert {item["role"] for item in record["inputs"]} == {
        "annotations", "patient_mapping", "projection", "split_index", "source_binding", "image_frame_manifest",
        "landmark", "image", "configuration"}
    assert len([item for item in record["inputs"] if item["role"] == "image"]) == 3
    assert record["sealing"]["opened_outcomes"] == ["train"] and record["sealing"]["sealed_outcomes_opened"] == []
    assert record["protocol_tag"] is None and record["environment"]["image_id"] is None
    assert record["environment"]["base_image_digests"] is None and record["environment"]["host_facts_reference"] is None
    assert record["environment"]["numerics"]["device"] == "cpu"
    assert record["environment"]["uv_lock_sha256"] == sha256_file(Path("uv.lock"))
    assert record["gpu_isolation"]["status"] == "NOT_APPLICABLE"
    assert record["code_verified_at_end"] is True and record["error_type"] is None
    assert record["invocation"]["kind"] == "python_api" and record["invocation"]["command"] is None
    assert "exact_process_command" in record["provenance_pending"]
    for name in ("configs/splits.yaml", "configs/base_model/classifier.yaml", "configs/cohorts.yaml"):
        assert record["config_sections"][name]["sha256"] == sha256_json(yaml.safe_load(Path(name).read_text()))
    assert {entry["path"] for entry in record["outputs"]} == {*report["files"], "B_padchest_gr.manifest.json", "publication.integrity.json"}
    for entry in record["outputs"]:
        target = options["out"] / entry["path"]
        assert sha256_file(target) == entry["sha256"] and target.stat().st_size == entry["bytes"]


@pytest.mark.parametrize("error_type,status", [(BindingError, "refused"), (OSError, "failed"), (ValueError, "failed"), (ZeroDivisionError, "failed")])
def test_failed_construction_records_type_without_private_message(options, monkeypatch, error_type, status):
    def fail(*args):
        raise error_type("PRIVATE_SYNTHETIC_PATIENT_VALUE")

    monkeypatch.setattr(padchest_tables, "inspect_image", fail)
    with pytest.raises(BindingError):
        padchest_gr.cohort_build(**options)
    path, = attempts(options)
    text = path.read_text()
    record = json.loads(text)
    assert record["status"] == status and record["error_type"] == error_type.__name__
    assert "PRIVATE_SYNTHETIC_PATIENT_VALUE" not in text
    assert record["outputs"] == [] and record["output_inventory_status"] == "NOT_COLLECTED_ON_FAILURE"
    assert record["code_verified_at_end"] is False and not options["out"].exists()


def test_failed_source_loading_does_not_invent_input_coverage_or_sealing(options):
    options["binding"].write_text('{}')
    with pytest.raises(BindingError):
        padchest_gr.cohort_build(**options)
    path, = attempts(options)
    record = json.loads(path.read_text())
    assert record["inputs"] == [] and record["inputs_receipt_sha256"] is None
    assert record["sealing"]["opened_outcomes"] is None and record["sealing"]["sealed_outcomes_opened"] is None


def test_second_attempt_preserves_first_failure(options, monkeypatch):
    original = padchest_tables.inspect_image
    monkeypatch.setattr(padchest_tables, "inspect_image", lambda *args: (_ for _ in ()).throw(OSError("cut")))
    with pytest.raises(BindingError):
        padchest_gr.cohort_build(**options)
    first, = attempts(options)
    before = inventory(first.parent)
    monkeypatch.setattr(padchest_tables, "inspect_image", original)
    padchest_gr.cohort_build(**options)
    assert inventory(first.parent) == before and len(attempts(options)) == 2
    assert {json.loads(path.read_text())["status"] for path in attempts(options)} == {"failed", "blocked"}


def test_abrupt_cut_keeps_partial_attempt_without_terminal_record(options, monkeypatch):
    monkeypatch.setattr(padchest_tables, "inspect_image", lambda *args: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        padchest_gr.cohort_build(**options)
    parent = options["out"].with_name("candidate.execution")
    partial, = parent.glob("*.partial")
    assert set(inventory(partial)) == {"started.json", "inputs.json"}
    assert not attempts(options) and not options["out"].exists()


@pytest.mark.parametrize("target", ["started.json", "inputs.json"])
def test_attempt_evidence_drift_is_not_silently_rewritten(options, monkeypatch, target):
    original = padchest_tables.inspect_image

    def mutate(*args):
        partial, = options["out"].with_name("candidate.execution").glob("*.partial")
        (partial / target).write_text('{}')
        return original(*args)

    monkeypatch.setattr(padchest_tables, "inspect_image", mutate)
    with pytest.raises(BindingError, match="evidence changed"):
        padchest_gr.cohort_build(**options)
    partial, = options["out"].with_name("candidate.execution").glob("*.partial")
    assert (partial / target).read_text() == '{}' and not (partial / "stage_record.json").exists()
    # Candidate bytes remain preserved; missing final provenance cannot bless it.
    assert options["out"].exists()


def test_failure_to_write_audit_record_refuses_and_preserves_partial(options, monkeypatch):
    original = cohort_attempt.write_json_atomic

    def fail(path, data):
        if path.name == "stage_record.json":
            raise OSError("PRIVATE_SYNTHETIC_PATH")
        return original(path, data)

    monkeypatch.setattr(cohort_attempt, "write_json_atomic", fail)
    monkeypatch.setattr(padchest_tables, "inspect_image", lambda *args: (_ for _ in ()).throw(ValueError("PRIVATE_ROW")))
    with pytest.raises(BindingError, match="evidence finalization failed") as error:
        padchest_gr.cohort_build(**options)
    assert "PRIVATE" not in str(error.value)
    partial, = options["out"].with_name("candidate.execution").glob("*.partial")
    assert (partial / "started.json").is_file() and not (partial / "stage_record.json").exists()


def test_actual_and_explicit_cli_invocations_are_distinguished(monkeypatch):
    monkeypatch.setattr(sys, "orig_argv", ["python", "-m", "cxr_audit.cli", "S01", "--run-id", "synthetic"])
    observed = cohort_attempt.cli_invocation(None)
    assert observed["command"] == sys.orig_argv and observed["kind"] == "python_process"
    supplied = cohort_attempt.cli_invocation(["S01", "--run-id", "synthetic"])
    assert supplied["command"] is None and supplied["supplied_cli_arguments"] == ["S01", "--run-id", "synthetic"]


def test_s01_cli_passes_invocation_without_changing_other_stages(monkeypatch):
    seen = []
    monkeypatch.setattr(padchest_gr, "cohort_build", lambda **options: seen.append(options))
    assert cli.main(["S01", "--run-id", "synthetic", "--schema-only"]) == 0
    assert seen[0]["_invocation"]["kind"] == "explicit_cli_arguments"
    assert seen[0]["_invocation"]["command"] is None


def test_environment_observation_does_not_initialize_cuda(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda: pytest.fail("CUDA initialized"))
    env = cohort_attempt.observed_environment()
    assert env["numerics"]["device"] == "cpu" and env["interop_threads"] >= 1


@pytest.mark.parametrize("target", ["stage_record.json", "unexpected.tmp"])
def test_preexisting_attempt_evidence_is_not_overwritten(options, monkeypatch, target):
    original = padchest_tables.inspect_image

    def plant(*args):
        partial, = options["out"].with_name("candidate.execution").glob("*.partial")
        (partial / target).write_text("preserved synthetic evidence")
        return original(*args)

    monkeypatch.setattr(padchest_tables, "inspect_image", plant)
    with pytest.raises(BindingError, match="inventory differs"):
        padchest_gr.cohort_build(**options)
    partial, = options["out"].with_name("candidate.execution").glob("*.partial")
    assert (partial / target).read_text() == "preserved synthetic evidence"
    assert options["out"].exists()


def test_preexisting_input_receipt_is_preserved_before_source_computation(options, monkeypatch):
    original = padchest_gr.load_release

    def plant(*args, **kwargs):
        result = original(*args, **kwargs)
        partial, = options["out"].with_name("candidate.execution").glob("*.partial")
        (partial / "inputs.json").write_text("preserved synthetic input evidence")
        return result

    monkeypatch.setattr(padchest_gr, "load_release", plant)
    monkeypatch.setattr(padchest_tables, "inspect_image", lambda *args: pytest.fail("Source computation started"))
    with pytest.raises(BindingError, match="evidence finalization failed"):
        padchest_gr.cohort_build(**options)
    partial, = options["out"].with_name("candidate.execution").glob("*.partial")
    assert (partial / "inputs.json").read_text() == "preserved synthetic input evidence"
    assert not options["out"].exists() and not (partial / "stage_record.json").exists()
