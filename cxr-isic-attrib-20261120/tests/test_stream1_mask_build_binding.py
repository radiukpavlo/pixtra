"""Generated-only controls for the exact CheXmask build/configuration binding."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import test_stream1_acceptance_components as components
import test_stream1_qc_capture as fixtures
import yaml

from cxr_audit.data import padchest_tables
from cxr_audit.data.padchest_gr import BindingError
from cxr_audit.data.qc_capture import load_qc_capture
from cxr_audit.data.qc_semantics import verify_captured_qc
from cxr_audit.data.qc_verification import QCInspectionError
from cxr_audit.provenance import cohort_attempt
from cxr_audit.provenance.hashing import sha256_file, sha256_json

MASK = "configs/source_bindings/chexmask.json"
bundle = fixtures.bundle
release_fixture = fixtures.release_fixture


def configuration_copy(tmp_path):
    expected = padchest_tables._configuration_sources()
    root = tmp_path / "configuration"
    for name in expected:
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((padchest_tables.repo_root() / name).read_bytes())
    return root, expected


@pytest.mark.parametrize("name", ["registry/semantic_registry.yaml", "configs/splits.yaml",
                                  "configs/base_model/classifier.yaml", "configs/cohorts.yaml", MASK])
@pytest.mark.parametrize("case", ["missing", "directory", "file_link", "ancestor_link"])
def test_all_configuration_sources_refuse_nonregular_or_linked_routes(tmp_path, monkeypatch, name, case):
    root, expected = configuration_copy(tmp_path)
    monkeypatch.setattr(padchest_tables, "repo_root", lambda: root)
    assert padchest_tables._configuration_sources() == expected
    path = root / name
    if case == "ancestor_link":
        parent = path.parent
        moved = parent.with_name(parent.name + "-moved")
        parent.rename(moved)
        parent.symlink_to(moved, target_is_directory=True)
    else:
        raw = path.read_bytes()
        path.unlink()
        if case == "directory":
            path.mkdir()
        elif case == "file_link":
            other = tmp_path / "linked-config"
            other.write_bytes(raw)
            path.symlink_to(other)
    with pytest.raises(BindingError, match="configuration source"):
        padchest_tables._configuration_sources()


def test_new_build_without_runtime_masks_binds_exact_bytes_and_preserves_other_limits(bundle, release_fixture, tmp_path):
    assert "mask_source" not in release_fixture[2]["runtime"]
    identity = bundle["source"]["publication_identity"]
    assert identity["configuration_sources"][MASK] == sha256_file(padchest_tables.repo_root() / MASK)
    path, _ = fixtures.prepare(bundle, release_fixture, tmp_path)
    result = verify_captured_qc(load_qc_capture(path))
    assert "mask_binding_bytes_not_build_bound" not in result["remaining"]
    assert "mask_binding_build_pin_absent" not in result["remaining"]
    assert "pending_A7_mask_readings" in result["remaining"]
    assert result["pending_checks"] == bundle["source"]["pending_checks"]
    assert result["analysis_eligible"] is False


def test_descriptor_rehash_of_whitespace_only_binding_swap_refuses(bundle, release_fixture, tmp_path):
    path, doc = fixtures.prepare(bundle, release_fixture, tmp_path)
    original = Path(doc["policy_inputs"]["mask_binding"]["path"]).read_bytes()
    replacement = tmp_path / "different-mask-binding.json"
    replacement.write_bytes(original + b"\n")
    assert json.loads(replacement.read_bytes()) == json.loads(original)
    doc["policy_inputs"]["mask_binding"] = fixtures.ref(replacement)
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(QCInspectionError, match="binding bytes differ"):
        verify_captured_qc(load_qc_capture(path))


def test_historical_absent_pin_retains_reason_and_all_other_checks(tmp_path, monkeypatch):
    source = components.source_release.__wrapped__(tmp_path)
    original_sources = padchest_tables._configuration_sources
    monkeypatch.setattr(padchest_tables, "_configuration_sources",
                        lambda: {k: v for k, v in original_sources().items() if k != MASK})
    data = components.bundle.__wrapped__(source, tmp_path, monkeypatch)
    path, _ = fixtures.prepare(data, source, tmp_path)
    captured = load_qc_capture(path)
    result = verify_captured_qc(captured)
    assert {"mask_binding_bytes_not_build_bound", "mask_binding_build_pin_absent"} <= set(result["remaining"])
    assert "pending_A7_mask_readings" in result["remaining"]
    assert result["counts"]["population"] == data["source"]["included"]
    assert result["pending_checks"] == data["source"]["pending_checks"]
    # A historical pin absence must not skip the remaining semantic checks.
    captured.policy_bytes["mask_binding"] = b'{"quality": {"threshold": 0.71}}'
    with pytest.raises(QCInspectionError):
        verify_captured_qc(captured)


@pytest.mark.parametrize("pin", [None, True, "not-a-hash", "A" * 64, "f" * 64])
def test_present_malformed_or_wrong_pin_refuses_explicitly(bundle, release_fixture, tmp_path, pin):
    path, _ = fixtures.prepare(bundle, release_fixture, tmp_path)
    captured = load_qc_capture(path)
    # Internal semantic boundary; the unmodified real DAG is still checked.
    captured.manifest["publication_identity"]["configuration_sources"][MASK] = pin
    with pytest.raises(QCInspectionError, match="build pin"):
        verify_captured_qc(captured)


def test_attempt_records_json_raw_only_and_preserves_four_yaml_canonical_entries(tmp_path, monkeypatch):
    root, expected = configuration_copy(tmp_path)
    raw_json = b'{"quality": {"threshold": 0.70}, "json_exponent": 1e3}'
    (root / MASK).write_bytes(raw_json)
    expected[MASK] = hashlib.sha256(raw_json).hexdigest()
    before = {name: {"sha256": sha256_json(yaml.safe_load((root / name).read_bytes())),
                     "hash_encoding": "sha256_json_loaded_yaml"} for name in expected if name != MASK}
    original_load = cohort_attempt.yaml.safe_load

    def yaml_only(value):
        assert value != raw_json.decode("utf-8"), "JSON binding was parsed as YAML"
        return original_load(value)

    monkeypatch.setattr(cohort_attempt, "repo_root", lambda: root)
    monkeypatch.setattr(cohort_attempt.yaml, "safe_load", yaml_only)
    attempt = cohort_attempt.CohortAttempt.__new__(cohort_attempt.CohortAttempt)
    attempt.partial = tmp_path / "attempt"
    attempt.partial.mkdir()
    (attempt.partial / "started.json").write_bytes(b"{}")
    attempt.input_receipt_sha256 = None
    release = SimpleNamespace(binding_path=tmp_path / "synthetic-binding.json", binding_sha256="a" * 64, binding={})
    attempt.bind_inputs(release=release, references=[], configuration_sources=expected, consumed_sections={})
    assert attempt.config_sections == before
    inputs = [r for r in attempt.inputs if r["role"] == "configuration"]
    assert len(inputs) == 5
    assert [r for r in inputs if r["path"] == MASK] == [
        {"namespace": "repository", "path": MASK, "role": "configuration", "sha256": expected[MASK]}]
