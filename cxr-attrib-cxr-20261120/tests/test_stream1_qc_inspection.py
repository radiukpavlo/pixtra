"""Single S01 CLI inspection and real rendered synthetic panel integrity."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import test_stream1_qc_capture as fixtures
from test_stream1_qc_semantics import rebind

from cxr_audit import cli
from cxr_audit.data.padchest_gr import load_release
from cxr_audit.data.padchest_tables import build_training_tables
from cxr_audit.data.qc_inspection import inspect_qc_components
from cxr_audit.data.qc_verification import QCInspectionError
from cxr_audit.provenance.hashing import sha256_file
from cxr_audit.provenance.stage_start import CodeExecution

bundle = fixtures.bundle
release_fixture = fixtures.release_fixture


def output(path, tmp_path):
    return tmp_path / "qc-component-inspections" / (sha256_file(path) + ".json")


def execution():
    return CodeExecution("S01", "synthetic-qc", "a" * 40)


def test_single_s01_cli_writes_hash_only_nonadmitting_receipt(bundle, release_fixture, tmp_path, capsys):
    path, _ = fixtures.prepare(bundle, release_fixture, tmp_path)
    out = output(path, tmp_path)
    assert cli.main(["S01", "--run-id", "synthetic-qc", "--inspect-qc-components", str(path),
                     "--out", str(out)]) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["schema"] == "cxr_audit.qc_component_inspection/1"
    assert report["status"] == "QC_COMPONENTS_INSPECTED_NOT_ACCEPTED"
    assert all(report[k] is False for k in ("computational_QC_verified", "manual_QC_verified",
                                            "manual_adjudication_performed", "analysis_eligible", "upload_authorized"))
    assert report["remaining_requirements"]["manifest_pending_checks"] == bundle["source"]["pending_checks"]
    assert report["limitations"] == bundle["source"]["qc"]["limitations"]
    assert report["sealed_partitions"] == "NOT_READ"
    assert not any("path" in row for row in report["input_bindings"])
    assert "padchest_gr/" not in capsys.readouterr().out.replace("padchest_gr/train", "scope")


def test_existing_receipt_and_candidate_output_are_preserved(bundle, release_fixture, tmp_path):
    path, _ = fixtures.prepare(bundle, release_fixture, tmp_path)
    out = output(path, tmp_path)
    out.parent.mkdir()
    out.write_bytes(b"preserve-existing")
    with pytest.raises(QCInspectionError):
        inspect_qc_components(capture=path, out=out, code_execution=execution())
    assert out.read_bytes() == b"preserve-existing"
    inside = bundle["candidate"].parent / (sha256_file(path) + ".json")
    with pytest.raises(QCInspectionError):
        inspect_qc_components(capture=path, out=inside, code_execution=execution())
    assert not inside.exists()


@pytest.mark.parametrize("mode", ["--schema-only", "--verify-folds", "--inspect-heads", "--render-qc", "--recover-publication"])
def test_cli_modes_refuse_before_cohort_source_open(tmp_path, monkeypatch, mode):
    from cxr_audit.data import padchest_gr

    monkeypatch.setattr(padchest_gr, "load_release", lambda *a, **kw: pytest.fail("Unexpected cohort source open"))
    assert cli.main(["S01", "--run-id", "synthetic-qc", "--inspect-qc-components", str(tmp_path / "absent.json"),
                     "--out", str(tmp_path / "out.json"), mode]) != 0


def rendered_capture(bundle, release_fixture, tmp_path):
    root, binding, _ = release_fixture
    target = tmp_path / "rendered-s01"
    report = build_training_tables(load_release(binding, root=root), target, render_qc=True, code_execution=execution())
    candidate = target / "B_padchest_gr.manifest.json"
    data = copy.copy(bundle)
    data.update(candidate=candidate, source=report,
                graph={"schema": bundle["graph"]["schema"], "scope": "padchest_gr/train",
                       "source_s01_manifest_sha256": sha256_file(candidate), "artifacts": [
                           {"id": "candidate", "role": "s01_candidate", **fixtures.ref(candidate), "depends_on": []},
                           {"id": "publication", "role": "s01_publication", **fixtures.ref(target / "publication.integrity.json"),
                            "depends_on": ["candidate"]}]})
    return fixtures.prepare(data, release_fixture, tmp_path)


def test_real_rendered_synthetic_png_and_receipt_bytes_verified(bundle, release_fixture, tmp_path):
    path, _ = rendered_capture(bundle, release_fixture, tmp_path)
    out = output(path, tmp_path)
    result = inspect_qc_components(capture=path, out=out, code_execution=execution())
    assert result["counts"]["actual_rendered_panels_verified"] == result["counts"]["selected"] > 0
    assert "unrendered_selected_panels" not in result["remaining_requirements"]["inspection_limits"]
    assert result["manual_adjudication_performed"] is False


def test_publication_race_preserves_changed_source_and_no_receipt(bundle, release_fixture, tmp_path, monkeypatch):
    from cxr_audit.data import qc_inspection

    path, _ = fixtures.prepare(bundle, release_fixture, tmp_path)
    out = output(path, tmp_path)
    original = qc_inspection.ac._publish_new
    target = bundle["candidate"].parent / "qc/summary.json"

    def drift(where, report, verify):
        target.write_bytes(b"changed-private-synthetic-input")
        return original(where, report, verify)

    monkeypatch.setattr(qc_inspection.ac, "_publish_new", drift)
    with pytest.raises(QCInspectionError):
        inspect_qc_components(capture=path, out=out, code_execution=execution())
    assert not out.exists()
    assert target.read_bytes() == b"changed-private-synthetic-input"


@pytest.mark.parametrize("case", ["adjudication", "registry_values", "png_not_png"])
def test_hash_consistent_rendered_evidence_forgery_refuses(bundle, release_fixture, tmp_path, case):
    path, doc = rendered_capture(bundle, release_fixture, tmp_path)
    graph = json.loads(Path(doc["source_graph"]["path"]).read_text(encoding="utf-8"))
    root = Path(next(n["path"] for n in graph["artifacts"] if n["role"] == "s01_candidate")).parent
    manual_path = root / "qc/manual_review.parquet"
    table = pq.read_table(manual_path)
    manual = table.to_pylist()
    row = manual[0]
    png = root / "qc" / row["panel_path"]
    receipt_path = png.with_suffix(".json")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if case == "adjudication":
        receipt["adjudication"] = "approved"
    elif case == "registry_values":
        receipt["registry_values"]["qc_nonconstant"] = not receipt["registry_values"]["qc_nonconstant"]
    else:
        png.write_bytes(b"not a PNG")
        row["panel_sha256"] = sha256_file(png)
        receipt["panel_sha256"] = row["panel_sha256"]
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    row["panel_receipt_sha256"] = sha256_file(receipt_path)
    pq.write_table(pa.Table.from_pylist(manual, schema=table.schema), manual_path)
    rebind(path, doc, root)
    out = output(path, tmp_path)
    with pytest.raises(QCInspectionError):
        inspect_qc_components(capture=path, out=out, code_execution=execution())
    assert not out.exists()
