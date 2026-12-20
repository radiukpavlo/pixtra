"""Synthetic S01 snapshot consistency, independent labels and constant parse count."""
import copy

import pytest
import test_stream1_padchest_adapter as adapter

from cxr_audit.data import padchest_gr, padchest_tables
from cxr_audit.data.padchest_gr import (
    BindingError,
    independent_core_label,
    load_release,
)
from cxr_audit.provenance.hashing import sha256_json
from cxr_audit.semantics import build_b
from cxr_audit.semantics.registry import load_registry


def test_build_parses_registry_twice_not_per_study(tmp_path, monkeypatch):
    root, config, _ = adapter.release_fixture.__wrapped__(tmp_path)
    release = load_release(config, root=root)
    calls = {"parse": 0, "prepare": 0}
    registry_objects, negative_maps = [], []
    actual_prepare = padchest_gr.prepare_normalizer
    actual_extract = build_b.extract

    def parse():
        calls["parse"] += 1
        return load_registry()

    def prepare(*args, **kwargs):
        calls["prepare"] += 1
        return actual_prepare(*args, **kwargs)

    def extract(*args, **kwargs):
        registry_objects.append(kwargs["registry"])
        return actual_extract(*args, **kwargs)

    def independent(*args, **kwargs):
        negative_maps.append(kwargs["negative_map"])
        result = independent_core_label(*args, **kwargs)
        fresh = {k: v for k, v in kwargs.items() if k != "negative_map"}
        assert result == independent_core_label(*args, **fresh)
        return result

    for module in (padchest_gr, padchest_tables, build_b):
        monkeypatch.setattr(module, "load_registry", parse)
    monkeypatch.setattr(padchest_tables, "prepare_normalizer", prepare)
    monkeypatch.setattr(padchest_tables, "extract", extract)
    monkeypatch.setattr(padchest_tables, "independent_core_label", independent)
    report = padchest_tables.build_training_tables(release, tmp_path / "built")
    assert report["included"] == 3
    assert calls == {"parse": 2, "prepare": 1}  # snapshot plus final source check
    assert len(registry_objects) == len(negative_maps) == 3
    assert all(r is registry_objects[0] for r in registry_objects)
    assert all(m is negative_maps[0] for m in negative_maps)
    assert report["registry_sha256"] == sha256_json(registry_objects[0])


@pytest.mark.parametrize("study_index", [0, 1])
def test_prepared_normalizer_matches_standalone_without_output_aliases(tmp_path, study_index):
    root, config, binding = adapter.release_fixture.__wrapped__(tmp_path)
    release = load_release(config, root=root)
    binding["negative_sentence_whitelist"]["entries"] = [
        {"sentence_en": "Synthetic unmatched negative.", "labels": ["consolidation"]},
    ]
    registry = load_registry()
    normalizer = padchest_gr.prepare_normalizer(binding, registry=registry)
    study = release.studies[study_index]
    rows, projection = release.master[study["StudyID"]], release.projections[study["ImageID"]]
    image = {"image_width": 10, "image_height": 10, "orientation_verified": True,
             "qc_finite": True, "qc_nonconstant": True}
    args = (study, rows, projection, image)
    expected = padchest_gr.normalize_study(*args, binding, [])
    result = normalizer(*args, [])
    assert result == expected
    row, lineage, label = build_b.extract(result[0], registry=registry)
    assert (row, lineage, label) == build_b.extract(expected[0])
    result[0]["supported_features"].clear()
    if study_index == 1:
        result[0]["findings"][0]["labels"].clear()
    binding["runtime"]["dataset_version"] = "synthetic-new-binding"
    binding["negative_sentence_whitelist"]["entries"].clear()
    assert normalizer(*args, []) == expected
    assert padchest_gr.prepare_normalizer(binding)(*args, [])[0]["meta"]["dataset_version"] == "synthetic-new-binding"


@pytest.mark.parametrize("drift", ["in_memory_registry", "source_registry", "binding"])
def test_build_refuses_snapshot_drift_before_output(tmp_path, monkeypatch, drift):
    root, config, _ = adapter.release_fixture.__wrapped__(tmp_path)
    release = load_release(config, root=root)
    actual_extract = build_b.extract
    calls = 0

    def parse():
        nonlocal calls
        calls += 1
        registry = load_registry()
        if drift == "source_registry" and calls == 2:
            registry["synthetic_drift"] = True
        return registry

    def extract(*args, **kwargs):
        result = actual_extract(*args, **kwargs)
        if drift == "in_memory_registry":
            kwargs["registry"]["synthetic_drift"] = True
        if drift == "binding":
            release.binding["runtime"]["dataset_version"] = "synthetic-drift"
        return result

    monkeypatch.setattr(padchest_tables, "load_registry", parse)
    monkeypatch.setattr(padchest_tables, "extract", extract)
    out = tmp_path / "refused"
    with pytest.raises(BindingError, match="changed during S01 construction"):
        padchest_tables.build_training_tables(release, out)
    assert not out.exists() and not out.with_name(out.name + ".pending").exists()


@pytest.mark.parametrize("positive,negative,normal,technical_ok,expected", [
    (True, False, False, True, 1),
    (True, True, False, True, None),
    (False, True, False, True, 0),
    (True, False, True, True, None),
    (True, False, False, False, None),
])
def test_independent_negative_lookup_preserves_conflicts_and_qc(positive, negative, normal, technical_ok, expected):
    findings = []
    if positive:
        findings.append({"abnormal": True, "labels": ["synthetic endpoint"]})
    if negative:
        findings.append({"abnormal": False, "sentence_en": "Synthetic absent."})
    whitelist = [{"sentence_en": "Synthetic absent.", "labels": ["synthetic endpoint"]}]
    negative_map = {e["sentence_en"]: set(e["labels"]) for e in whitelist}
    untouched = copy.deepcopy(negative_map)
    args = ({"findings": findings}, {"Normal"} if normal else set(), whitelist)
    kwargs = {"technical_ok": technical_ok, "core_tokens": {"synthetic endpoint"}}
    assert independent_core_label(*args, **kwargs) == expected
    assert independent_core_label(*args, **kwargs, negative_map=negative_map) == expected
    assert negative_map == untouched
