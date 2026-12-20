"""Synthetic recovery of the final S01 publication boundary, not unfinished builds."""
import json
from pathlib import Path

import pytest
from test_stream1_padchest_adapter import release_fixture as source_release
from test_stream1_publication import inventory

from cxr_audit.cli import build_parser
from cxr_audit.data import padchest_gr, padchest_tables
from cxr_audit.data.padchest_gr import BindingError, load_release
from cxr_audit.provenance import stage_start
from cxr_audit.provenance.hashing import sha256_file

release_fixture = source_release


@pytest.fixture
def interrupted(release_fixture, tmp_path, monkeypatch):
    root, config, _ = release_fixture
    out = tmp_path / "candidate"
    pending = tmp_path / "candidate.pending"
    state = {"commit": "a" * 40, "dirty": False}
    monkeypatch.setattr(stage_start, "git_state", lambda *args: dict(state))
    original = Path.rename

    def cut(path, target):
        if path == pending:
            raise OSError("PRIVATE_SYNTHETIC_POWER_CUT")
        return original(path, target)

    monkeypatch.setattr(Path, "rename", cut)
    options = {"run_id": "synthetic-recovery", "binding": config, "data_root": root, "out": out}
    with pytest.raises(BindingError, match="S01 source validation/build failed") as error:
        padchest_gr.cohort_build(**options)
    assert "PRIVATE_SYNTHETIC_POWER_CUT" not in str(error.value)
    monkeypatch.setattr(Path, "rename", original)
    assert pending.is_dir() and not out.exists()
    assert (pending / "publication.integrity.json").is_file()
    return options, pending, state


def test_explicit_recovery_keeps_all_candidate_bytes_and_records_attempt(interrupted, monkeypatch):
    options, pending, _ = interrupted
    before = inventory(pending)
    report_before = json.loads((pending / "B_padchest_gr.manifest.json").read_text())
    monkeypatch.setattr(padchest_tables, "inspect_image", lambda *args: pytest.fail("Recovery decoded an image"))
    monkeypatch.setattr(padchest_tables, "load_masks", lambda *args, **kwargs: pytest.fail("Recovery decoded a mask"))
    monkeypatch.setattr(padchest_tables, "write_typed_b", lambda *args, **kwargs: pytest.fail("Recovery rebuilt B"))
    report = padchest_gr.cohort_build(**options, recover_publication=True)
    assert report == report_before
    assert inventory(options["out"]) == before and not pending.exists()
    assert report["status"] == "BUILT_NOT_YET_ANALYSIS_ELIGIBLE"
    assert "resume_acceptance" in report["pending_checks"] and "full_stage_provenance" in report["pending_checks"]
    events = list(options["out"].with_name("candidate.publication-recovery").glob("*.json"))
    assert len(events) == 1
    event = json.loads(events[0].read_text())
    assert event["status"] == "PUBLISHED_CANDIDATE" and event["scope"] == "publication_only"
    assert event["manifest_sha256"] == before["B_padchest_gr.manifest.json"]
    assert event["code_execution"]["run_id"] == options["run_id"]
    assert event["lost_work_seconds"] is None and event["lost_work_status"] == "UNKNOWN"
    with pytest.raises(BindingError, match="already exists"):
        padchest_gr.cohort_build(**options, recover_publication=True)
    assert inventory(options["out"]) == before


@pytest.mark.parametrize("mutation", ["payload", "deleted", "extra", "symlink", "manifest", "integrity", "missing_receipt",
                                      "missing_manifest", "list_manifest", "source", "binding", "run_id", "commit", "dirty", "render_qc"])
def test_recovery_refuses_changed_or_incomplete_evidence(interrupted, mutation):
    options, pending, state = interrupted
    options = dict(options)
    target = pending / "train/B_padchest_gr.parquet"
    if mutation == "payload":
        target.write_bytes(b"private synthetic changed bytes")
    elif mutation == "deleted":
        target.unlink()
    elif mutation == "extra":
        (pending / "extra.tmp").write_text("preserved")
    elif mutation == "symlink":
        external = pending.parent / "outside.parquet"
        external.write_bytes(target.read_bytes())
        target.unlink()
        target.symlink_to(external)
    elif mutation in {"manifest", "list_manifest"}:
        (pending / "B_padchest_gr.manifest.json").write_text("[]" if mutation == "list_manifest" else '{"private": "sentinel"}')
    elif mutation == "integrity":
        (pending / "publication.integrity.json").write_text('{}')
    elif mutation == "missing_receipt":
        (pending / "publication.integrity.json").unlink()
    elif mutation == "missing_manifest":
        (pending / "B_padchest_gr.manifest.json").unlink()
    elif mutation == "source":
        (options["data_root"] / "synthetic0.png").write_bytes(b"private synthetic source change")
    elif mutation == "binding":
        config = json.loads(options["binding"].read_text())
        config["runtime"]["dataset_version"] = "different-synthetic-version"
        options["binding"].write_text(json.dumps(config))
    elif mutation == "run_id":
        options["run_id"] = "different-synthetic-run"
    elif mutation == "commit":
        state["commit"] = "b" * 40
    elif mutation == "dirty":
        state["dirty"] = True
    else:
        options["render_qc"] = True
    before = inventory(pending)
    with pytest.raises((BindingError, PermissionError)) as error:
        padchest_gr.cohort_build(**options, recover_publication=True)
    assert "private" not in str(error.value) and "sentinel" not in str(error.value)
    assert inventory(pending) == before and not options["out"].exists()
    assert not options["out"].with_name("candidate.publication-recovery").exists()


@pytest.mark.parametrize("policy", ["registry", "head", "qc", "split", "mask"])
def test_recovery_binds_consumed_configuration(interrupted, monkeypatch, policy):
    from dataclasses import replace

    options, pending, _ = interrupted
    if policy == "registry":
        original = padchest_tables.load_registry
        monkeypatch.setattr(padchest_tables, "load_registry", lambda: {**original(), "synthetic_extra": True})
    elif policy == "head":
        monkeypatch.setattr(padchest_tables, "_head_selection_policy", lambda: {"min_positive_train_studies": 101})
    elif policy == "qc":
        original = padchest_tables.load_qc_policy
        monkeypatch.setattr(padchest_tables, "load_qc_policy", lambda: {**original(), "synthetic_extra": True})
    elif policy == "split":
        original = padchest_tables.load_split_policy
        monkeypatch.setattr(padchest_tables, "load_split_policy", lambda: replace(original(), sha256="b" * 64))
    else:
        original = padchest_tables.load_mask_policy
        monkeypatch.setattr(padchest_tables, "load_mask_policy", lambda: replace(original(), quality_threshold=0.99))
    before = inventory(pending)
    with pytest.raises(BindingError, match="identity"):
        padchest_gr.cohort_build(**options, recover_publication=True)
    assert inventory(pending) == before and not options["out"].exists()


def test_second_power_cut_preserves_attempt_and_allows_next_verified_recovery(interrupted, monkeypatch):
    options, pending, _ = interrupted
    before = inventory(pending)
    original = Path.rename

    def cut(path, target):
        if path == pending:
            raise OSError("synthetic second power cut")
        return original(path, target)

    monkeypatch.setattr(Path, "rename", cut)
    with pytest.raises(BindingError):
        padchest_gr.cohort_build(**options, recover_publication=True)
    assert inventory(pending) == before and not options["out"].exists()
    directory = options["out"].with_name("candidate.publication-recovery")
    first, = directory.glob("*.json")
    first_hash = sha256_file(first)
    assert json.loads(first.read_text())["status"] == "VALIDATED_PUBLICATION_ATTEMPT"
    monkeypatch.setattr(Path, "rename", original)
    padchest_gr.cohort_build(**options, recover_publication=True)
    assert sha256_file(first) == first_hash and len(list(directory.glob("*.json"))) == 2
    assert inventory(options["out"]) == before


def test_recovery_does_not_bless_unbound_kernel_candidate(release_fixture, tmp_path, monkeypatch):
    root, config, _ = release_fixture
    out = tmp_path / "kernel"
    padchest_tables.build_training_tables(load_release(config, root=root), out)
    pending = out.with_name("kernel.pending")
    out.rename(pending)
    before = inventory(pending)
    monkeypatch.setattr(stage_start, "git_state", lambda *args: {"commit": "a" * 40, "dirty": False})
    with pytest.raises(BindingError, match="identity"):
        padchest_gr.cohort_build(run_id="synthetic-recovery", data_root=root, binding=config, out=out, recover_publication=True)
    assert inventory(pending) == before and not out.exists()


@pytest.mark.parametrize("mode", ["schema_only", "verify_folds"])
def test_incompatible_recovery_modes_refuse_before_sources(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(padchest_gr, "load_release", lambda *args, **kwargs: pytest.fail("Source accessed"))
    with pytest.raises(BindingError, match="incompatible"):
        padchest_gr.cohort_build(run_id="synthetic", out=tmp_path, recover_publication=True, **{mode: True})


def test_cli_exposes_publication_recovery_without_general_resume_claim():
    args = build_parser().parse_args(["S01", "--run-id", "synthetic-recovery", "--recover-publication"])
    assert args.recover_publication is True


@pytest.mark.parametrize("field,value", [("started_utc", "naive"), ("started_utc", "2999-01-01T00:00:00Z"),
                                        ("recorded_utc", "2026-01-01T00:00:00"), ("dirty", 0), ("stage", "S02")])
def test_recovery_refuses_invalid_execution_even_with_updated_hash_receipt(interrupted, field, value):
    options, pending, _ = interrupted
    manifest_path = pending / "B_padchest_gr.manifest.json"
    code_path = pending / "code_execution.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["code_execution"][field] = value
    code_path.write_text(json.dumps(manifest["code_execution"]))
    manifest["files"]["code_execution.json"] = sha256_file(code_path)
    manifest_path.write_text(json.dumps(manifest))
    integrity_path = pending / "publication.integrity.json"
    integrity = json.loads(integrity_path.read_text())
    integrity["manifest_sha256"] = sha256_file(manifest_path)
    integrity_path.write_text(json.dumps(integrity))
    before = inventory(pending)
    with pytest.raises(BindingError, match="execution record"):
        padchest_gr.cohort_build(**options, recover_publication=True)
    assert inventory(pending) == before and not options["out"].exists()


@pytest.mark.parametrize("configuration", ["configs/cohorts.yaml", "configs/source_bindings/chexmask.json"])
def test_late_configuration_byte_drift_refuses_original_publication(release_fixture, tmp_path, monkeypatch, configuration):
    root, config, _ = release_fixture
    original_sources = padchest_tables._configuration_sources
    original_write = padchest_tables.write_json_atomic
    changed = False

    def sources():
        result = original_sources()
        if changed:
            result[configuration] = "f" * 64
        return result

    def write(path, record):
        nonlocal changed
        result = original_write(path, record)
        if path.name == "B_padchest_gr.manifest.json":
            changed = True
        return result

    monkeypatch.setattr(padchest_tables, "_configuration_sources", sources)
    monkeypatch.setattr(padchest_tables, "write_json_atomic", write)
    out = tmp_path / "late-change"
    with pytest.raises(BindingError, match="configuration or identity changed"):
        padchest_tables.build_training_tables(load_release(config, root=root), out)
    assert not out.exists()
    assert (out.with_name(out.name + ".pending") / "B_padchest_gr.manifest.json").is_file()
    assert not (out.with_name(out.name + ".pending") / "publication.integrity.json").exists()
