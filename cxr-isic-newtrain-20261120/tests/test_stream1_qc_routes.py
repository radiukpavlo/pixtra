"""Actual synthetic producer controls for technical/decode/S02 QC routes."""
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import test_stream1_acceptance_components as components
import test_stream1_qc_capture as fixtures
from PIL import Image
from test_stream1_qc_inspection import output
from test_stream1_qc_semantics import rebind, semantic_only_control

from cxr_audit import cli
from cxr_audit.data.qc_capture import load_qc_capture
from cxr_audit.data.qc_semantics import verify_captured_qc
from cxr_audit.data.qc_verification import QCInspectionError


@pytest.fixture
def routes(tmp_path, monkeypatch):
    root, binding, body = components.source_release.__wrapped__(tmp_path)
    Image.fromarray(np.full((10, 10), 7, dtype=np.uint16)).save(root / "synthetic1.png")
    (root / "synthetic2.png").write_bytes(b"synthetic-corrupt-image")
    manifest_path = root / "images.json"
    images = json.loads(manifest_path.read_text())
    for row in images:
        row["source"].update(fixtures.ref(root / row["image_id"]))
        row["source"]["path"] = row["image_id"]
    manifest_path.write_text(json.dumps(images), encoding="utf-8")
    body["runtime"]["image_manifest"].update(fixtures.ref(manifest_path))
    body["runtime"]["image_manifest"]["path"] = manifest_path.name
    binding.write_text(json.dumps(body), encoding="utf-8")
    build = components.build_training_tables
    monkeypatch.setattr(components, "build_training_tables", lambda *a, **kw: build(*a, render_qc=True, **kw))
    bundle = components.bundle.__wrapped__((root, binding, body), tmp_path, monkeypatch)
    path, doc = fixtures.prepare(bundle, (root, binding, body), tmp_path)
    return path, doc, bundle


def test_real_corrupt_uniform_and_s02_producers_publish_nonadmitting_inspection(routes, tmp_path):
    path, _, bundle = routes
    out = output(path, tmp_path)
    assert cli.main(["S01", "--run-id", "synthetic-qc", "--inspect-qc-components", str(path), "--out", str(out)]) == 0
    result = json.loads(out.read_text())
    counts = result["counts"]
    assert counts["population"] == 3
    assert counts["constant_image_route_inferred"] == 1
    assert counts["S02_required_technical_exclusions_verified"] == 1
    assert counts["actual_rendered_panels_verified"] == counts["selected"] == 3
    assert bundle["source"]["excluded"] == 1
    assert "mask_binding_bytes_not_build_bound" not in result["remaining_requirements"]["inspection_limits"]
    assert "pending_A7_mask_readings" in result["remaining_requirements"]["inspection_limits"]
    for flag in ("analysis_eligible", "computational_QC_verified", "manual_QC_verified", "upload_authorized"):
        assert result[flag] is False


@pytest.mark.parametrize("case", ["constant", "decode", "s02", "image_source", "decode_boxes", "duplicate_provenance"])
def test_hash_consistent_route_forgery_is_refused(routes, case, monkeypatch):
    path, doc, bundle = routes
    root = bundle["candidate"].parent
    control = semantic_only_control(path, doc, root, monkeypatch)
    assert control["counts"]["S02_required_technical_exclusions_verified"] == 1
    if case == "constant":
        target = root / "train/Y_padchest_gr.parquet"
        table = pq.read_table(target)
        rows = table.to_pylist()
        row = next(row for row in rows if row["Y_pcgr_core__state"] == "QC_BLOCKED")
        row["Y_pcgr_core__state"] = "OBSERVED"
        pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), target)
    elif case == "decode":
        target = root / "cohort_exclusions.parquet"
        table = pq.read_table(target)
        rows = table.to_pylist()
        rows[0]["reason"] = "INVENTED_REASON"
        pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), target)
    elif case == "s02":
        node = next(n for n in bundle["graph"]["artifacts"] if n["role"] == "s02_unit"
                    and json.loads(Path(n["path"]).read_text())["excluded"])
        target = Path(node["path"])
        receipt = json.loads(target.read_text())
        receipt["excluded"][0]["reason"] = "nonfinite_intensity"
        target.write_text(json.dumps(receipt), encoding="utf-8")
        graph_path = Path(doc["source_graph"]["path"])
        graph = json.loads(graph_path.read_text())
        next(n for n in graph["artifacts"] if n["id"] == node["id"]).update(fixtures.ref(target))
        graph_path.write_text(json.dumps(graph), encoding="utf-8")
        doc["source_graph"] = fixtures.ref(graph_path)
        path.write_text(json.dumps(doc), encoding="utf-8")
        with pytest.raises(QCInspectionError):
            verify_captured_qc(load_qc_capture(path))
        return
    elif case == "duplicate_provenance":
        target = root / "B_padchest_gr.provenance.parquet"
        table = pq.read_table(target)
        rows = table.to_pylist()
        row = next(row for row in rows if row["feature"] != "mask_available")
        rows.append(dict(row))
        pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), target)
    else:
        target = root / "qc/manual_review.parquet"
        table = pq.read_table(target)
        rows = table.to_pylist()
        row = next(row for row in rows if (row["reasons"] == ["decode_failure"]) == (case == "decode_boxes"))
        receipt_path = (root / "qc" / row["panel_path"]).with_suffix(".json")
        receipt = json.loads(receipt_path.read_text())
        if case == "image_source":
            receipt["image_source"]["sha256"] = "0" * 64
        else:
            receipt["native_official_boxes"] = [[0, 0, 1, 1]]
        receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
        row["panel_receipt_sha256"] = fixtures.sha256_file(receipt_path)
        pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), target)
    rebind(path, doc, root)
    with pytest.raises(QCInspectionError):
        verify_captured_qc(load_qc_capture(path))
