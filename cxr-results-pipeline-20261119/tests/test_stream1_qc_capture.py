"""Actual synthetic producer bytes for the non-admitting QC byte layer."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import test_stream1_acceptance_components as components

from cxr_audit.config import repo_root
from cxr_audit.data.qc_capture import GROUPS, SCHEMA, load_qc_capture
from cxr_audit.data.qc_verification import QCInspectionError
from cxr_audit.provenance.hashing import sha256_file

bundle = components.bundle
release_fixture = components.release_fixture


def ref(path):
    return {"path": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size}


def prepare(data, release, tmp_path):
    graph = copy.deepcopy(data["graph"])
    binding = release[1]
    graph["artifacts"].append({"id": "source_binding", "role": "s01_source_binding", **ref(binding),
                               "depends_on": ["candidate"]})
    graph_path = tmp_path / "qc-graph.json"
    graph_path.write_text(json.dumps(graph), encoding="utf-8")
    root = data["candidate"].parent
    doc = {"schema": SCHEMA, "scope": "padchest_gr/train", "source_graph": ref(graph_path),
           **{group: {key: ref(root / relative) for key, relative in names.items()} for group, names in GROUPS.items()},
           "policy_inputs": {key: ref(repo_root() / relative) for key, relative in
                             {"cohorts": "configs/cohorts.yaml", "mask_binding": "configs/source_bindings/chexmask.json",
                              "registry": "registry/semantic_registry.yaml"}.items()}}
    path = tmp_path / "qc-capture.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path, doc


def test_captures_real_s01_publication_and_manifest_bound_bytes_without_receipt(bundle, release_fixture, tmp_path):
    path, _ = prepare(bundle, release_fixture, tmp_path)
    root = bundle["candidate"].parent
    before = {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    captured = load_qc_capture(path)
    assert set(captured.files) <= set(bundle["source"]["files"])
    assert "train/reference_geometry_padchest_gr.parquet" not in captured.files
    assert "normalized_padchest_gr_train.jsonl" in captured.files
    assert captured.files["qc/summary.json"] == (root / "qc/summary.json").read_bytes()
    assert captured.manifest["pending_checks"] == bundle["source"]["pending_checks"]
    captured.verify_unchanged()
    assert before == {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    assert not hasattr(captured, "analysis_eligible")


@pytest.mark.parametrize("case", ["scope", "schema", "extra", "group", "hash", "bool_size", "manifest_member",
                                  "unlisted_file", "missing_publication", "pending", "secret", "sealed"])
def test_invalid_capture_or_publication_refuses(bundle, release_fixture, tmp_path, case):
    path, doc = prepare(bundle, release_fixture, tmp_path)
    root = bundle["candidate"].parent
    if case == "scope": doc["scope"] = "mimic/train"
    elif case == "schema": doc["schema"] = "unknown"
    elif case == "extra": doc["accepted"] = True
    elif case == "group": doc["qc_bundle"]["invented"] = doc["qc_bundle"]["summary"]
    elif case == "hash": doc["qc_bundle"]["summary"]["sha256"] = "0" * 64
    elif case == "bool_size": doc["qc_bundle"]["summary"]["bytes"] = True
    elif case == "manifest_member": (root / "qc/summary.json").write_text("{}", encoding="utf-8")
    elif case == "unlisted_file": (root / "extra.json").write_text("{}", encoding="utf-8")
    elif case == "missing_publication": (root / "publication.integrity.json").unlink()
    elif case == "pending":
        graph = json.loads(Path(doc["source_graph"]["path"]).read_text(encoding="utf-8"))
        graph["artifacts"][0]["path"] = str(tmp_path / "s01.pending/B_padchest_gr.manifest.json")
        gp = Path(doc["source_graph"]["path"])
        gp.write_text(json.dumps(graph), encoding="utf-8")
        doc["source_graph"] = ref(gp)
    elif case == "secret": doc["source_graph"]["path"] = str(tmp_path / "credentials/graph.json")
    elif case == "sealed": doc["source_graph"]["path"] = str(tmp_path / "validation_gate/graph.json")
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(QCInspectionError):
        load_qc_capture(path)


@pytest.mark.parametrize("raw", [b'{"schema":0,"schema":1}', b'{"x":NaN}', b'{"x":Infinity}',
                                 b'{"x":1e9999}', b'not-json', b'[]'])
def test_strict_json_refuses_before_any_reference_io(tmp_path, monkeypatch, raw):
    from cxr_audit.data import qc_capture

    path = tmp_path / "qc-capture.json"
    path.write_bytes(raw)
    monkeypatch.setattr(qc_capture, "_ref", lambda *a: pytest.fail("Reference opened before schema validation"))
    with pytest.raises(QCInspectionError):
        load_qc_capture(path)


def test_recheck_detects_same_byte_inventory_addition(bundle, release_fixture, tmp_path):
    path, _ = prepare(bundle, release_fixture, tmp_path)
    captured = load_qc_capture(path)
    (captured.candidate_root / "extra").write_bytes(b"x")
    with pytest.raises(QCInspectionError):
        captured.verify_unchanged()


def test_invalid_late_policy_reference_refuses_before_graph_payload(bundle, release_fixture, tmp_path, monkeypatch):
    from cxr_audit.data import qc_capture

    path, doc = prepare(bundle, release_fixture, tmp_path)
    doc["policy_inputs"]["registry"]["bytes"] = True
    path.write_text(json.dumps(doc), encoding="utf-8")
    monkeypatch.setattr(qc_capture, "_ref", lambda *a: pytest.fail("Referenced payload opened before all shapes checked"))
    with pytest.raises(QCInspectionError):
        load_qc_capture(path)
