"""Synthetic S01 source-vocabulary bindings; no real source is opened."""
import json

import pytest
from test_stream1_padchest_adapter import receipt
from test_stream1_padchest_adapter import release_fixture as source_release

release_fixture = source_release

from cxr_audit.data import padchest_gr
from cxr_audit.data.padchest_gr import (
    BindingError,
    independent_core_label,
    load_release,
)
from cxr_audit.data.padchest_tables import build_training_tables
from cxr_audit.provenance.hashing import sha256_file, sha256_json


@pytest.mark.parametrize("tokens", [None, [], ["consolidation"], ["Consolidation"],
                                   ["alveolar pattern", "consolidation", "infiltrates", "consolidation"],
                                   [True]])
def test_core_binding_refuses_before_restricted_source_open(release_fixture, monkeypatch, tokens):
    root, config, binding = release_fixture
    binding["runtime"]["core_label_tokens"] = tokens
    config.write_text(json.dumps(binding))
    def forbidden(*args, **kwargs):
        raise AssertionError("source opened before vocabulary validation")
    monkeypatch.setattr(padchest_gr, "verify_source", forbidden)
    with pytest.raises(BindingError, match="vocabulary"):
        load_release(config, root=root)


@pytest.mark.parametrize("disposition", [
    {"status": "draft", "labels": [], "locations": []},
    {"status": "frozen", "labels": [], "locations": [], "extra": True},
    {"status": "frozen", "labels": ["Consolidation"], "locations": []},
    {"status": "frozen", "labels": [], "locations": [" right "]},
    {"status": "frozen", "labels": ["synthetic", "Synthetic"], "locations": []},
    {"status": "frozen", "labels": [""], "locations": []},
])
def test_invalid_disposition_refuses_before_source_open(release_fixture, monkeypatch, disposition):
    root, config, binding = release_fixture
    binding["runtime"]["positive_token_disposition"] = disposition
    config.write_text(json.dumps(binding))
    def forbidden(*args, **kwargs):
        raise AssertionError("source opened before disposition validation")
    monkeypatch.setattr(padchest_gr, "verify_source", forbidden)
    with pytest.raises(BindingError):
        load_release(config, root=root)


def test_independent_core_check_consumes_explicit_source_tokens():
    raw = {"findings": [{"abnormal": True, "labels": ["synthetic bound endpoint"]}]}
    assert independent_core_label(raw, set(), [], technical_ok=True,
                                  core_tokens={"synthetic bound endpoint"}) == 1
    assert independent_core_label(raw, set(), [], technical_ok=True,
                                  core_tokens={"synthetic different endpoint"}) == 0
    assert independent_core_label(raw, {"Normal"}, [], technical_ok=True,
                                  core_tokens={"synthetic bound endpoint"}) is None


@pytest.mark.parametrize("extra_pending", [False, True])
def test_exact_disposition_is_hash_bound_local_and_never_promotes(release_fixture, tmp_path, extra_pending):
    root, config, binding = release_fixture
    raw = json.loads((root / "reports.json").read_text())
    finding = raw[0]["findings"][0]
    finding["labels"].append("synthetic acknowledged")
    finding["locations"].append("synthetic location")
    if extra_pending:
        finding["labels"].append("synthetic still pending")
    (root / "reports.json").write_text(json.dumps(raw))
    binding["runtime"]["sources"]["annotations"] = receipt(root / "reports.json", root)
    disposition = {"status": "frozen", "labels": ["synthetic acknowledged"],
                   "locations": ["synthetic location"]}
    binding["runtime"]["positive_token_disposition"] = disposition
    config.write_text(json.dumps(binding))
    out = tmp_path / "tables"
    report = build_training_tables(load_release(config, root=root), out)
    inventory = json.loads((out / "unregistered_positive_token_inventory.json").read_text())
    assert inventory["binding_sha256"] == sha256_file(config)
    assert inventory["disposition_sha256"] == sha256_json(disposition)
    assert sum(item["disposition"] == "ACKNOWLEDGED_OUT_OF_SCOPE" for item in inventory["items"]) == 2
    assert report["unregistered_positive_token_types"] == 2 + int(extra_pending)
    assert report["undisposed_positive_token_types"] == int(extra_pending)
    assert ("positive_token_inventory_disposition" in report["pending_checks"]) == extra_pending
    assert report["core_label_counts"] == {"1": 1, "0": 2}
    assert report["status"] == "BUILT_NOT_YET_ANALYSIS_ELIGIBLE"
    assert "full_S01_acceptance" in report["pending_checks"]
    assert "synthetic acknowledged" not in str(report)
    assert "synthetic location" not in str(report)
