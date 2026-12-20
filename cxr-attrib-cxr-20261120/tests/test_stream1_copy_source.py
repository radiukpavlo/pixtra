"""Actual synthetic S01/fold/S02 files, with no copy or admission claims."""
import copy
import csv
import io
import json
import zipfile
from pathlib import Path

import pytest
import test_stream1_acceptance_components as component_tests
from test_stream1_acceptance_components import component, refresh
from test_stream1_padchest_adapter import csv_text, receipt
from test_stream1_padchest_adapter import release_fixture as source_release

from cxr_audit import cli
from cxr_audit.cloud.copy_source import inspect_copy_source
from cxr_audit.data.cache_verification import reverify_cache
from cxr_audit.provenance import acceptance_components as ac
from cxr_audit.provenance.hashing import sha256_file
from cxr_audit.provenance.stage_start import CodeExecution

bundle = component_tests.bundle
small_release = source_release


@pytest.fixture
def release_fixture(small_release):
    root, config, binding = small_release
    studies = json.loads((root / "reports.json").read_bytes())
    studies[0]["findings"][0]["boxes"] = []  # Typed NOT_LOCALIZABLE, never [] negative.
    with zipfile.ZipFile(root / "master.zip") as archive:
        master = list(csv.DictReader(io.StringIO(archive.read("master.csv").decode())))
    projection = list(csv.DictReader(io.StringIO((root / "projection.csv").read_text())))
    images = json.loads((root / "images.json").read_bytes())
    for i in range(3, 24):
        name, study = f"synthetic{i}.png", f"synthetic-study-{i}"
        (root / name).write_bytes((root / "synthetic1.png").read_bytes())
        row = {**master[1], "StudyID": study, "ImageID": name, "PatientID": f"synthetic-p{i}"}
        master.append(row)
        studies.append({**copy.deepcopy(studies[1]), "StudyID": study, "ImageID": name})
        projection.append({**projection[1], "ImageID": name})
        images.append({**images[1], "image_id": name, "source": receipt(root / name, root)})
    with zipfile.ZipFile(root / "master.zip", "w") as archive:
        archive.writestr("master.csv", csv_text(master))
    (root / "reports.json").write_text(json.dumps(studies))
    (root / "projection.csv").write_text(csv_text(projection))
    (root / "images.json").write_text(json.dumps(images))
    split = [{key: row[key] for key in ("StudyID", "ImageID", "PatientID", "split")} for row in master]
    (root / "split_index.csv").write_text(csv_text(split))
    for role, filename in (("annotations", "reports.json"), ("patient_mapping", "master.zip"), ("projection", "projection.csv")):
        binding["runtime"]["sources"][role] = receipt(root / filename, root)
    binding["runtime"]["image_manifest"] = receipt(root / "images.json", root)
    binding["runtime"]["training_source_contract"]["split_index"] = receipt(root / "split_index.csv", root)
    config.write_text(json.dumps(binding))
    return root, config, binding


@pytest.fixture
def source(bundle, release_fixture):
    data = bundle
    binding = release_fixture[1]
    data["graph"]["artifacts"].append({"id": "binding", "role": "s01_source_binding", "path": str(binding),
                                      "sha256": sha256_file(binding), "bytes": binding.stat().st_size,
                                      "depends_on": ["candidate"]})
    refresh(data)
    data["out"] = data["out"].parent / "hmac_source_inventory.json"
    data["numeric"] = data["out"].parent / "numeric.json"
    reverify_cache(source_manifest=data["candidate"], data_root=release_fixture[0],
                   cache_root=Path(component(data, "s02_identity")["path"]).parent, out=data["numeric"],
                   execution=CodeExecution("S02", "synthetic-numeric", "a" * 40))
    return data


def inspect(data, **options):
    return inspect_copy_source(graph=data["graph_path"], out=data["out"], code_execution=data["execution"], **options)


def test_actual_source_numeric_and_unknown_geometry_are_bound_without_admission(source):
    before = {p: sha256_file(p) for p in source["out"].parent.rglob("*") if p.is_file()}
    result = inspect(source, numeric_receipt=source["numeric"])
    assert result == json.loads(source["out"].read_bytes())
    assert result["source_rows"] == result["included"] == 24 and result["excluded"] == 0
    assert result["source_box_state_counts"] == {"OBSERVED": 23, "NOT_LOCALIZABLE": 1}
    assert result["numeric_receipt_binding_verified"] is True
    assert result["numeric_receipt_sha256"] == sha256_file(source["numeric"])
    for key in ("analysis_eligible", "real_input_admission", "upload_authorized", "original_source_authenticated",
                "manual_QC_verified", "complete_frozen_heads_verified", "actual_copy_files_snapshot_verified",
                "HMAC_content_comparison_performed", "shared_acceptance_receipt_written", "numeric_recomputation_performed"):
        assert result[key] is False
    assert all(sha256_file(p) == digest for p, digest in before.items())
    text = source["out"].read_text()
    assert str(source["out"].parent) not in text and "padchest_gr/synthetic" not in text
    with pytest.raises(ac.ComponentInspectionError, match="new hmac_source_inventory"):
        inspect(source)


def test_single_cli_missing_numeric_is_explicitly_incomplete(source, capsys):
    assert cli.main(["S03", "--run-id", "synthetic-source", "--inspect-copy-source", str(source["graph_path"]),
                     "--out", str(source["out"])]) == 0
    assert json.loads(capsys.readouterr().out)["upload_authorized"] is False
    result = json.loads(source["out"].read_bytes())
    assert result["numeric_receipt_binding_verified"] is False and result["numeric_receipt_sha256"] is None


@pytest.mark.parametrize("field,value", [("source_manifest_sha256", "b" * 64), ("cache_manifest_sha256", "b" * 64),
                                         ("execution_receipt_sha256", "b" * 64), ("cache_identity_sha256", "b" * 64),
                                         ("included", 23), ("cache_equality_checked", True),
                                         ("whole_cache_pixel_equality_verified", True), ("upload_authorized", True)])
def test_numeric_binding_or_promotion_forgery_refuses(source, field, value):
    document = json.loads(source["numeric"].read_bytes())
    document[field] = value
    source["numeric"].write_text(json.dumps(document))
    with pytest.raises(ac.ComponentInspectionError, match="Numeric component"):
        inspect(source, numeric_receipt=source["numeric"])
    assert not source["out"].exists()


@pytest.mark.parametrize("role", ["s01_source_binding", "fold_reverification", "s02_manifest"])
def test_incomplete_role_inventory_refuses(source, role):
    source["graph"]["artifacts"] = [n for n in source["graph"]["artifacts"] if n["role"] != role]
    refresh(source)
    with pytest.raises(ac.ComponentInspectionError):
        inspect(source)
    assert not source["out"].exists()


@pytest.mark.parametrize("segment", [".env", "credentials", "validation_gate", "MIMIC", "cache.partial"])
def test_private_or_unpublished_route_refuses_before_graph_read(source, monkeypatch, segment):
    forbidden = source["out"].parent / segment / "graph.json"
    original = Path.read_bytes
    def read(path):
        assert path != forbidden, "Forbidden route was read"
        return original(path)
    monkeypatch.setattr(Path, "read_bytes", read)
    with pytest.raises(ac.ComponentInspectionError):
        inspect_copy_source(graph=forbidden, out=source["out"], code_execution=source["execution"])


def test_snapshot_drift_refuses_publication(source, monkeypatch):
    original = ac._publish_new
    def changed(path, report, verify):
        source["numeric"].write_text("changed")
        return original(path, report, verify)
    monkeypatch.setattr(ac, "_publish_new", changed)
    with pytest.raises(ac.ComponentInspectionError, match="differs"):
        inspect(source, numeric_receipt=source["numeric"])
    assert not source["out"].exists()


def test_modes_and_orphan_numeric_refuse_before_inputs(capsys):
    assert cli.main(["S03", "--run-id", "synthetic-source", "--numeric-receipt", "/absent.json"]) != 0
    capsys.readouterr()
    assert cli.main(["S03", "--run-id", "synthetic-source", "--inspect-copy-source", "/absent.json",
                     "--inspect-components", "/absent.json", "--out", "/absent/hmac_source_inventory.json"]) != 0


@pytest.mark.parametrize("argument", ["graph", "out", "numeric_receipt"])
def test_relative_top_level_routes_refuse_before_any_file_read(tmp_path, monkeypatch, argument):
    from cxr_audit.provenance import stage_start

    monkeypatch.setattr(stage_start, "git_state", lambda *a, **kw: {"commit": "a" * 40, "dirty": False})
    def forbidden(*args, **kwargs):
        pytest.fail("Relative route reached file I/O")
    monkeypatch.setattr(Path, "read_bytes", forbidden)
    arguments = {"graph": tmp_path / "graph.json", "out": tmp_path / "hmac_source_inventory.json",
                 "numeric_receipt": tmp_path / "numeric.json",
                 "code_execution": CodeExecution("S03", "synthetic-relative", "a" * 40)}
    arguments[argument] = Path("relative") / ("hmac_source_inventory.json" if argument == "out" else "input.json")
    with pytest.raises(ac.ComponentInspectionError, match="must be absolute"):
        inspect_copy_source(**arguments)


def test_numeric_credential_route_refuses_before_source_payload_read(tmp_path, monkeypatch):
    from cxr_audit.provenance import stage_start

    monkeypatch.setattr(stage_start, "git_state", lambda *a, **kw: {"commit": "a" * 40, "dirty": False})
    def forbidden(*args, **kwargs):
        pytest.fail("Credential route reached file I/O")
    monkeypatch.setattr(Path, "read_bytes", forbidden)
    with pytest.raises(ac.ComponentInspectionError, match="credential or environment"):
        inspect_copy_source(graph=tmp_path / "graph.json", out=tmp_path / "hmac_source_inventory.json",
                            numeric_receipt=tmp_path / ".env", code_execution=CodeExecution("S03", "synthetic-secret", "a" * 40))
