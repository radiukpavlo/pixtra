"""Synthetic end-to-end captured semantic checks without a published receipt."""
from __future__ import annotations

import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import test_stream1_qc_capture as fixtures

from cxr_audit.data.qc_capture import GROUPS, load_qc_capture
from cxr_audit.data.qc_semantics import _yaml, verify_captured_qc
from cxr_audit.data.qc_verification import QCInspectionError
from cxr_audit.provenance.hashing import sha256_file

bundle = fixtures.bundle
release_fixture = fixtures.release_fixture


def rebind(path, doc, root):
    """Keep every capture/publication hash consistent after a payload attack."""
    manifest_path = root / "B_padchest_gr.manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"] = {name: sha256_file(root / name) for name in manifest["files"]}
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    pub = root / "publication.integrity.json"
    body = json.loads(pub.read_text(encoding="utf-8"))
    body["manifest_sha256"] = sha256_file(manifest_path)
    pub.write_text(json.dumps(body), encoding="utf-8")
    gp = path.parent / "qc-graph.json"
    graph = json.loads(gp.read_text(encoding="utf-8"))
    graph["source_s01_manifest_sha256"] = sha256_file(manifest_path)
    for node in graph["artifacts"]:
        if node["role"] in {"s01_candidate", "s01_publication"}:
            node.update(fixtures.ref(manifest_path if node["role"] == "s01_candidate" else pub))
    gp.write_text(json.dumps(graph), encoding="utf-8")
    doc["source_graph"] = fixtures.ref(gp)
    for group, names in GROUPS.items():
        doc[group] = {key: fixtures.ref(root / relative) for key, relative in names.items()}
    path.write_text(json.dumps(doc), encoding="utf-8")


def semantic_only_control(path, doc, root, monkeypatch):
    """Isolate semantic forgeries from dependent DAG pins, with an accepted control.

    Rebinding a mutated S01 manifest intentionally leaves old fold/S02 references.
    This test double applies only to semantic-route tests; separate positive tests
    execute the real complete component DAG and the single-stage CLI unchanged.
    """
    from cxr_audit.data import qc_semantics

    monkeypatch.setattr(qc_semantics.ac, "_component_checks", lambda *a, **kw: None)
    rebind(path, doc, root)
    control = verify_captured_qc(load_qc_capture(path))
    assert control["analysis_eligible"] is False
    return control


def test_actual_source_dag_and_policy_row_mechanics_preserve_all_acceptance_holds(bundle, release_fixture, tmp_path):
    path, _ = fixtures.prepare(bundle, release_fixture, tmp_path)
    captured = load_qc_capture(path)
    result = verify_captured_qc(captured)
    assert result["counts"]["population"] == bundle["source"]["qc"]["population"]
    assert result["pending_checks"] == bundle["source"]["pending_checks"]
    for key in ("original_source_authenticated", "computational_QC_verified", "manual_adjudication_performed", "analysis_eligible"):
        assert result[key] is False
    assert "unrendered_selected_panels" in result["remaining"]
    assert result["counts"]["actual_rendered_panels_verified"] == 0
    assert all("sample_id" not in key for key in result)


@pytest.mark.parametrize("case", ["technical_flag", "mask_geometry_flag", "mask_observed_count", "mask_quality_flag"])
def test_hash_consistent_row_forgery_refused_against_actual_captured_source(bundle, release_fixture, tmp_path, case, monkeypatch):
    path, doc = fixtures.prepare(bundle, release_fixture, tmp_path)
    root = bundle["candidate"].parent
    semantic_only_control(path, doc, root, monkeypatch)
    if case == "technical_flag":
        triage_path = root / "qc/triage.parquet"
        table = pq.read_table(triage_path)
        rows = table.to_pylist()
        rows[0]["technical_qc_pass"] = not rows[0]["technical_qc_pass"]
        pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), triage_path)
        mp = root / "qc/manual_review.parquet"
        manual = pq.read_table(mp)
        copies = manual.to_pylist()
        for row in copies:
            if row["sample_id"] == rows[0]["sample_id"]:
                row["technical_qc_pass"] = rows[0]["technical_qc_pass"]
        pq.write_table(pa.Table.from_pylist(copies, schema=manual.schema), mp)
    else:
        target = root / "chexmask/mask_records_padchest_gr.parquet"
        table = pq.read_table(target)
        rows = table.to_pylist()
        key = {"mask_geometry_flag": "geometry_qc_pass", "mask_observed_count": "observed_e3m_cells",
               "mask_quality_flag": "mask_qc_pass"}[case]
        rows[0][key] = rows[0][key] + 1 if key == "observed_e3m_cells" else not rows[0][key]
        pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), target)
    rebind(path, doc, root)
    captured = load_qc_capture(path)
    with pytest.raises(QCInspectionError):
        verify_captured_qc(captured)


@pytest.mark.parametrize("case", ["cohorts", "registry", "mask_binding"])
def test_captured_policy_bytes_not_independent_hash_declarations(bundle, release_fixture, tmp_path, case):
    path, _ = fixtures.prepare(bundle, release_fixture, tmp_path)
    captured = load_qc_capture(path)
    captured.policy_bytes[case] = b"{}"
    with pytest.raises(QCInspectionError):
        verify_captured_qc(captured)


def test_duplicate_yaml_keys_are_refused():
    with pytest.raises(QCInspectionError):
        _yaml(b"x: 1\nx: 2\n")


def test_standard_registry_yaml_merge_preserves_explicit_override():
    assert _yaml(b"base: &base {x: 1, y: 2}\nitem: {<<: *base, x: 3}\n")["item"] == {"x": 3, "y": 2}
    with pytest.raises(QCInspectionError):
        _yaml(b"base: &base {x: 1}\nitem: {<<: *base, x: 2, x: 3}\n")
