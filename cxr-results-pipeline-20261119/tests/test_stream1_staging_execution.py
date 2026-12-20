"""Synthetic S03 inspection identity; no approval, upload or real source access."""
import json

import numpy as np
import pytest
import test_stream1_staging as staging_tests
from test_stream1_staging import RATES, item

from cxr_audit.cloud import staging
from cxr_audit.cloud.allowlist import CloudPolicyError
from cxr_audit.provenance import stage_start
from cxr_audit.provenance.hashing import sha256_file, sha256_json
from cxr_audit.provenance.staging_snapshot import StagingSnapshot

transport_fixture = staging_tests.transport_fixture


@pytest.fixture
def inspection(transport_fixture, tmp_path, monkeypatch):
    canvas, _, table, transport = transport_fixture
    root = tmp_path / "repository"
    (root / "configs/v4").mkdir(parents=True)
    config = root / "configs/v4/cloud.yaml"
    config.write_text(json.dumps({"rates_snapshot": RATES}))
    evidence = root / "protocol/qualification/s05a_synthetic_completion_20261019.json"
    evidence.parent.mkdir(parents=True)
    evidence.write_text(json.dumps({"status": "completed_and_verified", "fit_id": "convnext_tiny_seed17",
                                    "trunk": {"sha256": "e" * 64}, "archive": {"path": "/archive/trunk.pt"}}))
    package = tmp_path / "private-local-package.json"
    package.write_text(json.dumps({"files": [item(canvas), item(table, kind="manifest")], "transport": transport}))
    target = tmp_path / "output/receipt.json"
    state = {"commit": "a" * 40, "dirty": False}
    monkeypatch.setattr(stage_start, "git_state", lambda *a: dict(state))
    monkeypatch.setattr(staging, "repo_root", lambda: root)
    return {"root": root, "canvas": canvas, "package": package, "config": config, "evidence": evidence,
            "target": target, "state": state}


def run(fixture):
    return staging.cloud_stage(run_id="synthetic-s03", manifest=str(fixture["package"]), destination="modal",
                               dry_run=True, out=str(fixture["target"]))


def test_report_binds_consumed_bytes_config_code_without_local_paths(inspection):
    result = run(inspection)
    report = json.loads(inspection["target"].read_text())
    provenance = report["inspection_provenance"]
    assert provenance["code_execution"]["stage"] == "S03"
    assert provenance["code_execution"]["code_commit"] == "a" * 40
    assert provenance["code_execution"]["dirty"] is False
    assert provenance["code_execution"]["run_id"] == "synthetic-s03"
    assert provenance["full_stage_provenance"] is False
    assert provenance["partitions_checked"] == ["train"] and provenance["freeze_markers_checked"] == []
    for role, key in [("input_manifest", "package"), ("configuration", "config"), ("s05a_completion", "evidence")]:
        record, = [r for r in provenance["inputs"] if r["role"] == role]
        assert record["sha256"] == sha256_file(inspection[key]) and record["bytes"] == inspection[key].stat().st_size
    assert provenance["consumed_sections_sha256"] == {"cloud.rates_snapshot": sha256_json(RATES)}
    assert str(inspection["package"].parent) not in json.dumps(report)
    assert result["report_sha256"] == sha256_file(inspection["target"])
    assert report["status"] == "DRAFT_HG9_BLOCKED" and result["uploads_performed"] == 0
    assert "HG-9" in report["preconditions_remaining"]


@pytest.mark.parametrize("change", ["package", "config", "evidence", "remove_evidence", "add_evidence", "commit", "dirty"])
def test_drift_after_validation_refuses_without_report_or_companions(inspection, monkeypatch, change):
    original = staging.build_dry_run
    def mutate(*args, **kwargs):
        result = original(*args, **kwargs)
        if change in {"package", "config", "evidence"}:
            path = inspection[change]
            path.write_bytes(path.read_bytes() + b" ")
        elif change == "remove_evidence":
            inspection["evidence"].unlink()
        elif change == "add_evidence":
            inspection["evidence"].with_name("s05a_added_completion_20261019.json").write_text("{}")
        else:
            inspection["state"].update({"commit": "b" * 40} if change == "commit" else {"dirty": True})
        return result
    monkeypatch.setattr(staging, "build_dry_run", mutate)
    with pytest.raises(PermissionError):
        run(inspection)
    assert not inspection["target"].exists()
    assert not list(inspection["target"].parent.glob("canvas_manifest_*.json"))


def test_late_payload_drift_preserves_companion_but_refuses_report(inspection, monkeypatch):
    original = StagingSnapshot.verify
    calls = 0
    def mutate(snapshot):
        nonlocal calls
        calls += 1
        if calls == 2:
            np.save(inspection["canvas"], np.ones((2, 512, 512), dtype=np.float32))
        return original(snapshot)
    monkeypatch.setattr(StagingSnapshot, "verify", mutate)
    with pytest.raises(CloudPolicyError, match="payload changed"):
        run(inspection)
    assert not inspection["target"].exists()
    assert len(list(inspection["target"].parent.glob("canvas_manifest_*.json"))) == 1
    assert np.load(inspection["canvas"]).min() == 1


@pytest.mark.parametrize("key", ["package", "config", "evidence", "target"])
def test_linked_input_or_output_refuses_without_overwrite(inspection, key):
    path = inspection[key]
    path.parent.mkdir(parents=True, exist_ok=True)
    other = path.with_name(path.name + ".real")
    if path.exists():
        path.rename(other)
    else:
        other.write_text("preserve")
    before = other.read_bytes()
    path.symlink_to(other)
    with pytest.raises(CloudPolicyError, match="linked"):
        run(inspection)
    assert path.is_symlink() and other.read_bytes() == before


def test_existing_report_is_preserved_before_input_read(inspection, monkeypatch):
    inspection["target"].parent.mkdir()
    inspection["target"].write_bytes(b"preserve-existing-evidence")
    monkeypatch.setattr(StagingSnapshot, "read_json", lambda *a, **kw: pytest.fail("input read after existing report"))
    with pytest.raises(PermissionError, match="evidence exists"):
        run(inspection)
    assert inspection["target"].read_bytes() == b"preserve-existing-evidence"


def test_malformed_completion_evidence_is_sanitized_at_cli(inspection, capsys):
    from cxr_audit import cli
    inspection["evidence"].write_text("PRIVATE_SYNTHETIC_SENTINEL")
    assert cli.main(["S03", "--run-id", "synthetic-s03", "--dry-run", "--manifest", str(inspection["package"]),
                     "--destination", "modal", "--out", str(inspection["target"])]) == cli.EXIT_REFUSED
    output = capsys.readouterr()
    assert "JSONDecodeError" in output.err and not output.out
    assert "PRIVATE_SYNTHETIC_SENTINEL" not in output.err and str(inspection["root"]) not in output.err
    assert not inspection["target"].exists()


def test_public_initializer_uses_the_recorded_model_snapshot(inspection, monkeypatch):
    weights = inspection["root"] / "synthetic.pth"
    weights.write_bytes(b"synthetic-public-weights")
    row = item(weights, dataset="imagenet", partition="resnet50", kind="weights")
    pin = {"file": weights.name, "bytes": row["bytes"], "sha256": row["sha256"]}
    (inspection["root"] / "configs/v4/models.yaml").write_text(json.dumps({"backbones": {"resnet50": pin}}))
    package = json.loads(inspection["package"].read_text())
    package["files"].append(row)
    inspection["package"].write_text(json.dumps(package))
    monkeypatch.setattr(staging, "load_v4", lambda *a, **kw: pytest.fail("configuration reopened instead of using snapshot"))
    run(inspection)
    provenance = json.loads(inspection["target"].read_text())["inspection_provenance"]
    assert provenance["consumed_sections_sha256"]["models.backbones.resnet50"] == sha256_json(pin)
    assert any(r["name"] == "configs/v4/models.yaml" for r in provenance["inputs"])


def test_marker_bytes_are_recorded_and_drift_refused(inspection, monkeypatch):
    # Unit-test the recorder after a mocked gate; actual gate semantics have separate tests.
    package = [item(inspection["canvas"], partition="validation_select")]
    inspection["package"].write_text(json.dumps(package))
    marker = inspection["root"] / "artifacts/synthetic-s03/PROTOCOL_TAG.json"
    marker.parent.mkdir(parents=True)
    marker.write_text('{"synthetic_gate_fixture": true}')
    monkeypatch.setattr(staging, "require_partition_access", lambda *a, **kw: ("PROTOCOL_TAG.json",))
    run(inspection)
    provenance = json.loads(inspection["target"].read_text())["inspection_provenance"]
    assert provenance["freeze_markers_checked"] == ["PROTOCOL_TAG.json"]
    assert any(r["role"] == "freeze_marker" and r["sha256"] == sha256_file(marker) for r in provenance["inputs"])
    inspection["target"] = inspection["target"].with_name("new-receipt.json")
    original = staging.build_dry_run
    def mutate(*args, **kwargs):
        result = original(*args, **kwargs)
        marker.write_text('{"synthetic_gate_fixture": false}')
        return result
    monkeypatch.setattr(staging, "build_dry_run", mutate)
    with pytest.raises(CloudPolicyError, match="input evidence changed"):
        run(inspection)
    assert not inspection["target"].exists()


@pytest.mark.parametrize("helper", ["s03", "s01_cache", "s01_attempt"])
def test_relative_evidence_refuses_real_linked_working_directory(tmp_path, monkeypatch, helper):
    from pathlib import Path

    from cxr_audit.data.cohort_units import _unlinked as cache_unlinked
    from cxr_audit.provenance.cohort_attempt import _unlinked as attempt_unlinked
    from cxr_audit.provenance.staging_snapshot import require_unlinked

    real = tmp_path / "real"
    (real / "nested").mkdir(parents=True)
    alias = tmp_path / "linked-ancestor"
    alias.symlink_to(real, target_is_directory=True)
    # On Linux getcwd is physical; do not mock it into retaining a lexical alias.
    monkeypatch.chdir(alias / "nested")
    check = {"s03": require_unlinked, "s01_cache": cache_unlinked, "s01_attempt": attempt_unlinked}[helper]
    with pytest.raises(PermissionError, match="absolute"):
        check(Path("new-evidence.json"))
    with pytest.raises(PermissionError, match="linked"):
        check(alias / "nested/new-evidence.json")
    check(real / "nested/new-evidence.json")  # an explicit physical absolute path is unambiguous
    assert not (real / "nested/new-evidence.json").exists()


@pytest.mark.parametrize("same_root", [False, True])
def test_inspection_discloses_separate_config_root_without_blessing_it(inspection, monkeypatch, same_root):
    if same_root:
        monkeypatch.setattr(staging, "__file__", str(inspection["root"] / "src/cxr_audit/cloud/staging.py"))
    run(inspection)
    report = json.loads(inspection["target"].read_text())
    provenance = report["inspection_provenance"]
    assert provenance["evidence_root_is_code_root"] is same_root
    assert provenance["evidence_root_git_state"] == {"commit": "a" * 40, "dirty": False}
    assert provenance["code_execution"]["code_commit"] == "a" * 40
    assert provenance["full_stage_provenance"] is False
    assert report["status"] == "DRAFT_HG9_BLOCKED"
    assert str(inspection["root"]) not in json.dumps(report)


@pytest.mark.parametrize("config_state", [
    {"commit": "b" * 40, "dirty": True, "branch": "synthetic-config"},
    {"commit": "unknown", "dirty": "unknown", "branch": "unknown"},
])
def test_config_root_git_is_observed_separately_from_clean_executing_code(inspection, monkeypatch, config_state):
    from pathlib import Path
    def inspect(path):
        return dict(config_state) if Path(path) == inspection["root"] else dict(inspection["state"])
    monkeypatch.setattr(stage_start, "git_state", inspect)
    run(inspection)
    provenance = json.loads(inspection["target"].read_text())["inspection_provenance"]
    assert provenance["evidence_root_git_state"] == config_state
    assert provenance["evidence_root_is_code_root"] is False
    assert provenance["code_execution"]["code_commit"] == "a" * 40
    assert provenance["code_execution"]["dirty"] is False


def test_config_root_git_drift_refuses_even_when_executing_code_is_unchanged(inspection, monkeypatch):
    from pathlib import Path
    root_state = {"commit": "b" * 40, "dirty": False, "branch": "synthetic-config"}
    def inspect(path):
        return dict(root_state) if Path(path) == inspection["root"] else dict(inspection["state"])
    monkeypatch.setattr(stage_start, "git_state", inspect)
    original = staging.build_dry_run
    def mutate(*args, **kwargs):
        result = original(*args, **kwargs)
        root_state["commit"] = "c" * 40
        return result
    monkeypatch.setattr(staging, "build_dry_run", mutate)
    with pytest.raises(CloudPolicyError, match="evidence-root Git state changed"):
        run(inspection)
    assert not inspection["target"].exists()
    assert not list(inspection["target"].parent.glob("canvas_manifest_*.json"))


@pytest.mark.parametrize("field", ["package", "target"])
def test_cli_refuses_relative_input_or_output_before_opening_it(inspection, monkeypatch, field):
    from pathlib import Path
    monkeypatch.chdir(inspection["package"].parent)
    inspection[field] = Path(inspection[field].name)
    with pytest.raises(CloudPolicyError, match="absolute"):
        run(inspection)
    assert not inspection["target"].exists()


@pytest.mark.parametrize("kind", ["cache", "attempt"])
def test_relative_constructor_does_not_hide_linked_cwd_before_path_guard(tmp_path, monkeypatch, kind):
    from pathlib import Path

    from cxr_audit.data.cohort_units import StudyUnitCache
    from cxr_audit.provenance.cohort_attempt import CohortAttempt

    real = tmp_path / "physical"
    real.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(real, target_is_directory=True)
    monkeypatch.chdir(alias)
    monkeypatch.setattr(stage_start, "git_state", lambda *a: {"commit": "a" * 40, "dirty": False})
    execution = stage_start.CodeExecution("S01", "synthetic-absolute-path", "a" * 40)
    with pytest.raises(PermissionError, match="absolute"):
        if kind == "cache":
            StudyUnitCache(Path("cache"), publication_identity={}, inputs=[], unit_size=1,
                           execution=execution, forbidden=[])
        else:
            CohortAttempt(out=Path("candidate"), execution=execution, source_root=real)
    assert not list(real.iterdir())
