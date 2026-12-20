"""Actual synthetic component producers; no real data, approval or final acceptance."""
import copy
import json
import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import test_stream1_detector_geometry as geometry_tests
from test_stream1_padchest_adapter import release_fixture as source_release

from cxr_audit import cli
from cxr_audit.data import fold_verification as fv
from cxr_audit.data import padchest_canvas as pc
from cxr_audit.data.padchest_gr import load_release
from cxr_audit.data.padchest_tables import build_training_tables
from cxr_audit.provenance import acceptance_components as ac
from cxr_audit.provenance import stage_start
from cxr_audit.provenance.hashing import hash_ids, sha256_file, sha256_json

release_fixture = source_release
geometry_source = geometry_tests.produced


def save(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def refresh(data):
    for node in data["graph"]["artifacts"]:
        path = Path(node["path"])
        node.update(sha256=sha256_file(path), bytes=path.stat().st_size)
    save(data["graph_path"], data["graph"])


def component(data, role):
    return next(node for node in data["graph"]["artifacts"] if node["role"] == role)


@pytest.fixture
def bundle(release_fixture, tmp_path, monkeypatch):
    monkeypatch.setattr(stage_start, "git_state", lambda *a, **kw: {"commit": "a" * 40, "dirty": False})
    image_root, binding, _ = release_fixture
    s01 = tmp_path / "s01"
    source = build_training_tables(load_release(binding, root=image_root), s01,
                                   code_execution=stage_start.CodeExecution("S01", "synthetic-s01", "a" * 40))
    candidate = s01 / "B_padchest_gr.manifest.json"
    s02 = tmp_path / "s02"
    cache = pc.build_padchest_cache(source_manifest=candidate, data_root=image_root, out=s02, shard_size=2,
                                    code_execution=stage_start.CodeExecution("S02", "synthetic-s02", "a" * 40))
    historical = tmp_path / "historical"
    historical.mkdir()
    table = pq.read_table(s01 / "train_allocations.parquet")
    table = table.rename_columns(["is_anchor" if name == "anchor" else name for name in table.column_names])
    table = table.append_column("Y_must_not_decode", pa.array(["SYNTHETIC_PRIVATE_OUTCOME"] * len(table)))
    saved = historical / "cohort.parquet"
    pq.write_table(table, saved)
    ref = tmp_path / "historical-reference.json"
    save(ref, {"schema": "cxr_audit.saved_v3_folds/1", "scope": "train_only", "origin": "saved_v3_cohort",
               "source": {"path": saved.name, "sha256": sha256_file(saved), "bytes": saved.stat().st_size}})
    comparison = tmp_path / "fold-comparison.json"
    arguments = {"candidate_manifest": candidate, "reference_receipt": ref, "reference_root": historical,
                 "code_execution": stage_start.CodeExecution("S01", "synthetic-fold", "a" * 40)}
    fv.compare_saved_folds(**arguments, out=comparison)
    reverification = tmp_path / "fold-reverification.json"
    fv.reverify_saved_fold_receipt(**arguments, comparison_receipt=comparison, out=reverification)
    entries = []
    def add(key, role, path, deps=(), **extra):
        entries.append({"id": key, "role": role, "path": str(path), "sha256": sha256_file(path),
                        "bytes": path.stat().st_size, "depends_on": list(deps), **extra})
    add("candidate", "s01_candidate", candidate)
    add("publication", "s01_publication", s01 / "publication.integrity.json", ["candidate"])
    add("saved", "saved_v3_reference", ref, source_root=str(historical))
    add("comparison", "fold_comparison", comparison, ["candidate", "saved"])
    add("reverification", "fold_reverification", reverification, ["comparison"])
    add("identity", "s02_identity", s02 / "identity.json", ["candidate"])
    unit_ids = []
    for index, unit in enumerate(cache["units"]):
        key = f"unit_{index}"
        unit_ids.append(key)
        add(key, "s02_unit", s02 / unit["directory"] / "receipt.json", ["identity"])
    add("execution", "s02_execution", s02 / cache["execution_receipt"]["path"], ["identity", *unit_ids])
    add("cache", "s02_manifest", s02 / "manifest.json", ["candidate", "identity", "execution", *unit_ids])
    graph = {"schema": ac.GRAPH_SCHEMA, "scope": ac.SCOPE,
             "source_s01_manifest_sha256": sha256_file(candidate), "artifacts": entries}
    graph_path = tmp_path / "component-graph.json"
    save(graph_path, graph)
    return {"graph": graph, "graph_path": graph_path, "out": tmp_path / "inspection.json",
            "execution": stage_start.CodeExecution("S03", "synthetic-inspection", "a" * 40),
            "candidate": candidate, "historical": saved, "source": source}


def inspect(data):
    return ac.inspect_component_graph(graph=data["graph_path"], out=data["out"], code_execution=data["execution"])


def test_actual_producer_components_are_inspected_without_any_admission(bundle):
    before = {Path(node["path"]): Path(node["path"]).read_bytes() for node in bundle["graph"]["artifacts"]}
    result = inspect(bundle)
    assert result == json.loads(bundle["out"].read_text())
    assert result["schema"] == ac.INSPECTION_SCHEMA and result["component_counts"]["s02_unit"] == 2
    assert result["files_hashed"] > len(before)
    for flag in ("analysis_eligible", "upload_authorized", "real_input_admission", "historical_reference_authenticated",
                 "component_producer_identity_authenticated", "manual_QC_verified", "S02_on_the_fly_acceptance_verified",
                 "full_stage_provenance_verified"):
        assert result[flag] is False
    assert set(ac.REMAINING) == set(result["remaining_requirements"])
    text = bundle["out"].read_text()
    assert str(bundle["out"].parent) not in text and "padchest_gr/synthetic" not in text
    assert "SYNTHETIC_PRIVATE_OUTCOME" not in text
    assert all(path.read_bytes() == raw for path, raw in before.items())


def test_actual_fold_values_defeat_a_handwritten_hash_consistent_match(bundle):
    rows = pq.read_table(bundle["historical"]).to_pylist()
    rows[0]["outer_fold"] = (rows[0]["outer_fold"] + 1) % 5
    pq.write_table(pa.Table.from_pylist(rows), bundle["historical"])
    reference_node = component(bundle, "saved_v3_reference")
    reference_path = Path(reference_node["path"])
    reference = json.loads(reference_path.read_text())
    reference["source"].update(sha256=sha256_file(bundle["historical"]), bytes=bundle["historical"].stat().st_size)
    save(reference_path, reference)
    comparison_path = Path(component(bundle, "fold_comparison")["path"])
    comparison = json.loads(comparison_path.read_text())
    comparison.update(reference_receipt_sha256=sha256_file(reference_path),
                      reference_allocation_sha256=sha256_file(bundle["historical"]))
    # All declared byte hashes are refreshed; VERIFIED_MATCH and zero differences
    # still cannot hide the actual fold mutation in the historical allocation.
    save(comparison_path, comparison)
    refresh(bundle)
    with pytest.raises(ac.ComponentInspectionError, match="actual allocation comparison"):
        inspect(bundle)
    assert not bundle["out"].exists()


@pytest.mark.parametrize("role", ["s02_identity", "s02_manifest"])
def test_hash_consistent_swapped_source_is_refused(bundle, role):
    other = copy.deepcopy(bundle["source"])
    other["synthetic_source_revision"] = "different-cohort"
    other_path = bundle["out"].parent / "other-source.json"
    save(other_path, other)
    node = component(bundle, role)
    path = Path(node["path"])
    value = json.loads(path.read_text())
    value["source_manifest_sha256"] = sha256_file(other_path)
    save(path, value)
    refresh(bundle)
    assert all(sha256_file(Path(n["path"])) == n["sha256"] for n in bundle["graph"]["artifacts"])
    with pytest.raises(ac.ComponentInspectionError, match="another source|source, coverage"):
        inspect(bundle)
    assert not bundle["out"].exists()


def test_rehashed_unit_payload_cannot_substitute_another_source_row(bundle):
    node = component(bundle, "s02_unit")
    path = Path(node["path"])
    receipt = json.loads(path.read_text())
    geometry = path.parent / "geometry.parquet"
    table = pq.read_table(geometry)
    rows = table.to_pylist()
    rows[0]["sample_id"] = "padchest_gr/private-substituted-source"
    pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), geometry)
    keys = path.parent / "rows.csv"
    lines = keys.read_text().splitlines()
    lines[1] = rows[0]["sample_id"] + "," + ",".join(lines[1].split(",")[1:])
    keys.write_text("\n".join(lines) + "\n")
    receipt["ordered_row_sha256"] = hash_ids(row["sample_id"] for row in rows)
    receipt["files"].update({name: sha256_file(path.parent / name) for name in ("rows.csv", "geometry.parquet")})
    save(path, receipt)
    refresh(bundle)
    with pytest.raises(ac.ComponentInspectionError) as error:
        inspect(bundle)
    assert "private-substituted-source" not in str(error.value) and not bundle["out"].exists()


@pytest.mark.parametrize("mutation", ["cycle", "missing_dependency", "duplicate_id", "alias_path", "extra_field", "unknown_role"])
def test_graph_refuses_before_component_payload_access(bundle, monkeypatch, mutation):
    nodes = bundle["graph"]["artifacts"]
    if mutation == "cycle":
        nodes[0]["depends_on"] = [nodes[-1]["id"]]
    elif mutation == "missing_dependency":
        nodes[-1]["depends_on"].append("absent_component")
    elif mutation == "duplicate_id":
        nodes.append(copy.deepcopy(nodes[0]))
    elif mutation == "alias_path":
        nodes[-1]["path"] = nodes[0]["path"]
    elif mutation == "extra_field":
        nodes[0]["accepted"] = True
    else:
        nodes[-1]["role"] = "final_acceptance"
    save(bundle["graph_path"], bundle["graph"])
    original = ac._Snapshot.capture
    def graph_only(self, path, **options):
        assert path == bundle["graph_path"], "component bytes opened before graph refusal"
        return original(self, path, **options)
    monkeypatch.setattr(ac._Snapshot, "capture", graph_only)
    with pytest.raises(ac.ComponentInspectionError):
        inspect(bundle)
    assert not bundle["out"].exists()


@pytest.mark.parametrize("mutation", ["unit_inventory", "missing_payload"])
def test_incomplete_hash_consistent_cache_receipts_refuse(bundle, mutation):
    if mutation == "unit_inventory":
        missing = component(bundle, "s02_unit")
        bundle["graph"]["artifacts"].remove(missing)
        for node in bundle["graph"]["artifacts"]:
            node["depends_on"] = [key for key in node["depends_on"] if key != missing["id"]]
    else:
        node = component(bundle, "s02_unit")
        path = Path(node["path"])
        receipt = json.loads(path.read_text())
        del receipt["files"]["geometry.parquet"]
        save(path, receipt)
    refresh(bundle)
    with pytest.raises(ac.ComponentInspectionError, match="inventory is incomplete|inventory is incomplete or reordered"):
        inspect(bundle)
    assert not bundle["out"].exists()


def test_sealed_source_metadata_refuses_before_any_other_component_is_hashed(bundle, monkeypatch):
    source = json.loads(bundle["candidate"].read_text())
    source["partition_files"]["validation_gate"] = source["partition_files"]["train"]
    source["files"]["validation_gate/NEVER_OPEN.parquet"] = "b" * 64
    save(bundle["candidate"], source)
    refresh(bundle)
    bundle["graph"]["source_s01_manifest_sha256"] = sha256_file(bundle["candidate"])
    save(bundle["graph_path"], bundle["graph"])
    original = ac._Snapshot.capture
    def metadata_only(self, path, **options):
        assert path in {bundle["graph_path"], bundle["candidate"]}, "payload hashed before source-scope refusal"
        return original(self, path, **options)
    monkeypatch.setattr(ac._Snapshot, "capture", metadata_only)
    with pytest.raises(ac.ComponentInspectionError, match="training scope"):
        inspect(bundle)
    assert not bundle["out"].exists()


def test_unknown_declared_payload_path_refuses_before_it_is_hashed(bundle, monkeypatch):
    node = component(bundle, "fold_reverification")
    forbidden = bundle["out"].parent / "sealed-outcomes.parquet"
    forbidden.write_bytes(b"SYNTHETIC_PRIVATE_PAYLOAD")
    node.update(path=str(forbidden), sha256=sha256_file(forbidden), bytes=forbidden.stat().st_size)
    save(bundle["graph_path"], bundle["graph"])
    original = ac._Snapshot.capture
    def no_payload(self, path, **options):
        assert path != forbidden, "declared payload opened as a component"
        return original(self, path, **options)
    monkeypatch.setattr(ac._Snapshot, "capture", no_payload)
    with pytest.raises(ac.ComponentInspectionError, match="JSON metadata"):
        inspect(bundle)


def test_dynamic_payload_drift_refuses_without_repairing_evidence(bundle, monkeypatch):
    original = ac._publish_new
    payload = Path(component(bundle, "s02_unit")["path"]).parent / "canvases.npy"
    def changed(path, report, verify):
        raw = payload.read_bytes()
        payload.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
        return original(path, report, verify)
    monkeypatch.setattr(ac, "_publish_new", changed)
    before = payload.read_bytes()
    with pytest.raises(ac.ComponentInspectionError, match="pinned hash"):
        inspect(bundle)
    assert payload.read_bytes() != before and not bundle["out"].exists()


def test_existing_output_refuses_before_graph_read(bundle, monkeypatch):
    bundle["out"].write_bytes(b"preserve-existing")
    monkeypatch.setattr(ac._Snapshot, "capture", lambda *a, **kw: pytest.fail("input opened after existing output"))
    with pytest.raises(ac.ComponentInspectionError, match="already exists"):
        inspect(bundle)
    assert bundle["out"].read_bytes() == b"preserve-existing"


def test_concurrent_output_is_never_replaced(bundle, monkeypatch):
    original = ac.os.link
    def race(source, target):
        Path(target).write_bytes(b"preserve-concurrent")
        return original(source, target)
    monkeypatch.setattr(ac.os, "link", race)
    with pytest.raises(ac.ComponentInspectionError):
        inspect(bundle)
    assert bundle["out"].read_bytes() == b"preserve-concurrent"


def test_linked_component_refuses_and_preserves_target(bundle):
    path = Path(component(bundle, "s02_unit")["path"])
    original = path.read_bytes()
    real = path.with_name("receipt-original.json")
    path.rename(real)
    path.symlink_to(real)
    with pytest.raises(ac.ComponentInspectionError):
        inspect(bundle)
    assert path.is_symlink() and real.read_bytes() == original and not bundle["out"].exists()


def test_cli_has_explicit_inspection_mode_and_keeps_upload_hold(bundle, capsys):
    assert cli.main(["S03", "--run-id", "synthetic-inspection", "--inspect-components", str(bundle["graph_path"]),
                     "--out", str(bundle["out"])]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["analysis_eligible"] is printed["upload_authorized"] is False
    assert str(bundle["out"].parent) not in json.dumps(printed)
    assert cli.main(["S03", "--run-id", "synthetic-inspection", "--inspect-components", str(bundle["graph_path"]),
                     "--out", str(bundle["out"]), "--destination", "modal"]) == cli.EXIT_REFUSED
    assert cli.main(["S03", "--run-id", "synthetic-inspection", "--manifest", "absent.json", "--destination", "modal"]) == cli.EXIT_REFUSED


def test_shared_real_admission_boundary_refuses_without_any_file_read(monkeypatch):
    monkeypatch.setattr(Path, "read_bytes", lambda *a: pytest.fail("real admission opened a file"))
    with pytest.raises(ac.ComponentInspectionError, match="final receipt-backed acceptance is unavailable"):
        ac.require_real_input_acceptance()


def forbid_component_access(monkeypatch, blocked, hits=None):
    """Watch byte reads, hashes, ordinary opens and both Parquet entrypoints."""
    def guard(function):
        def checked(path, *args, **kwargs):
            if isinstance(path, (str, Path)) and Path(path) in blocked:
                if hits is not None:
                    hits.append("blocked file access")
                raise AssertionError("sealed/aliased bytes accessed before refusal")
            return function(path, *args, **kwargs)
        return checked
    monkeypatch.setattr(Path, "read_bytes", guard(Path.read_bytes))
    monkeypatch.setattr(Path, "open", guard(Path.open))
    monkeypatch.setattr(ac, "sha256_file", guard(ac.sha256_file))
    monkeypatch.setattr(pq, "ParquetFile", guard(pq.ParquetFile))
    monkeypatch.setattr(pq, "read_table", guard(pq.read_table))


def retarget_historical_reference(data, relative, target):
    """Keep every component's byte/hash crosslinks consistent after relocation."""
    reference_path = Path(component(data, "saved_v3_reference")["path"])
    reference = json.loads(reference_path.read_text())
    reference["source"].update(path=relative, sha256=sha256_file(target), bytes=target.stat().st_size)
    save(reference_path, reference)
    comparison_path = Path(component(data, "fold_comparison")["path"])
    comparison = json.loads(comparison_path.read_text())
    comparison.update(reference_receipt_sha256=sha256_file(reference_path), reference_allocation_sha256=sha256_file(target))
    save(comparison_path, comparison)
    verification_path = Path(component(data, "fold_reverification")["path"])
    verification = json.loads(verification_path.read_text())
    verification["comparison_receipt_sha256"] = sha256_file(comparison_path)
    verification["recomputed_comparison"].update(reference_receipt_sha256=sha256_file(reference_path),
                                                reference_allocation_sha256=sha256_file(target))
    save(verification_path, verification)
    refresh(data)


@pytest.mark.parametrize("segment", ["validation_select", "validation_gate", "test", "RSNA", "MIMIC", "external_rsna", "EXTERNAL_MIMIC"])
def test_graph_in_explicit_nontraining_parent_refuses_before_bytes_or_hash(bundle, monkeypatch, segment):
    moved = bundle["out"].parent / segment / "component-graph.json"
    moved.parent.mkdir()
    moved.write_bytes(bundle["graph_path"].read_bytes())
    bundle["graph_path"] = moved
    forbid_component_access(monkeypatch, {moved})
    with pytest.raises(ac.ComponentInspectionError, match="sealed or external path segments"):
        inspect(bundle)
    assert not bundle["out"].exists()


@pytest.mark.parametrize("role", ["s01_candidate", "fold_comparison", "fold_reverification"])
def test_valid_component_in_casefolded_sealed_parent_refuses_before_access(bundle, monkeypatch, role):
    node = component(bundle, role)
    original = Path(node["path"])
    moved = bundle["out"].parent / "VaLiDaTiOn_GaTe" / original.name
    moved.parent.mkdir()
    moved.write_bytes(original.read_bytes())
    node["path"] = str(moved)
    save(bundle["graph_path"], bundle["graph"])
    forbid_component_access(monkeypatch, {moved})
    with pytest.raises(ac.ComponentInspectionError, match="sealed or external path segments"):
        inspect(bundle)
    assert not bundle["out"].exists()


def test_valid_s02_cache_in_sealed_parent_refuses_before_metadata_or_payload(bundle, monkeypatch):
    original = Path(component(bundle, "s02_identity")["path"]).parent
    moved = bundle["out"].parent / "TeSt" / "s02"
    shutil.copytree(original, moved)
    for node in bundle["graph"]["artifacts"]:
        if node["role"].startswith("s02_"):
            node["path"] = str(moved / Path(node["path"]).relative_to(original))
    save(bundle["graph_path"], bundle["graph"])
    blocked = {path for path in moved.rglob("*") if path.is_file()}
    forbid_component_access(monkeypatch, blocked)
    with pytest.raises(ac.ComponentInspectionError, match="sealed or external path segments"):
        inspect(bundle)
    assert not bundle["out"].exists()


def test_historical_dynamic_test_path_refuses_before_hash_or_parquet_open(bundle, monkeypatch):
    moved = bundle["historical"].parent / "test" / bundle["historical"].name
    moved.parent.mkdir()
    moved.write_bytes(bundle["historical"].read_bytes())
    retarget_historical_reference(bundle, "test/" + moved.name, moved)
    forbid_component_access(monkeypatch, {moved})
    with pytest.raises(ac.ComponentInspectionError, match="sealed or external path segments"):
        inspect(bundle)
    assert not bundle["out"].exists()


def test_historical_source_root_in_sealed_parent_refuses_before_access(bundle, monkeypatch):
    node = component(bundle, "saved_v3_reference")
    moved = bundle["out"].parent / "EXTERNAL_RSNA" / "historical"
    shutil.copytree(Path(node["source_root"]), moved)
    node["source_root"] = str(moved)
    save(bundle["graph_path"], bundle["graph"])
    forbid_component_access(monkeypatch, {path for path in moved.rglob("*") if path.is_file()})
    with pytest.raises(ac.ComponentInspectionError, match="sealed or external path segments"):
        inspect(bundle)
    assert not bundle["out"].exists()


@pytest.mark.parametrize("include_manifest", [True, False])
def test_truncated_execution_cannot_be_relinked_to_complete_manifest(bundle, include_manifest):
    node = component(bundle, "s02_execution")
    execution_path = Path(node["path"])
    execution = json.loads(execution_path.read_text())
    removed = next(n for n in bundle["graph"]["artifacts"] if n["role"] == "s02_unit" and n["id"] == node["depends_on"][-1])
    execution["units"] = execution["units"][:-1]
    node["depends_on"].remove(removed["id"])
    save(execution_path, execution)
    manifest_node = component(bundle, "s02_manifest")
    manifest_path = Path(manifest_node["path"])
    manifest = json.loads(manifest_path.read_text())
    manifest["execution_receipt"]["sha256"] = sha256_file(execution_path)
    save(manifest_path, manifest)
    if not include_manifest:
        bundle["graph"]["artifacts"].remove(manifest_node)
    refresh(bundle)
    assert all(sha256_file(Path(n["path"])) == n["sha256"] for n in bundle["graph"]["artifacts"])
    with pytest.raises(ac.ComponentInspectionError, match="cover the complete normalized source"):
        inspect(bundle)
    assert not bundle["out"].exists()


def test_historical_in_root_alias_refuses_before_resolution_hash_or_parquet(bundle, monkeypatch):
    target = bundle["historical"]
    before = target.read_bytes()
    alias = target.with_name("historical-alias.parquet")
    alias.symlink_to(target)
    retarget_historical_reference(bundle, alias.name, alias)
    forbid_component_access(monkeypatch, {alias, target})
    with pytest.raises(ac.ComponentInspectionError, match="CloudPolicyError"):
        inspect(bundle)
    monkeypatch.undo()
    assert alias.is_symlink() and target.read_bytes() == before and not bundle["out"].exists()


def test_historical_alias_drift_between_component_checks_is_refused_before_open(bundle, monkeypatch):
    historical = bundle["historical"]
    target = historical.with_name("preserved-allocation.parquet")
    before = historical.read_bytes()
    blocked = set()
    forbid_component_access(monkeypatch, blocked)
    original = fv._read_allocations
    changed = False
    def drift(path, **options):
        nonlocal changed
        if not changed and not options.get("historical", False):
            historical.rename(target)
            historical.symlink_to(target)
            blocked.update({historical, target})
            changed = True
        return original(path, **options)
    monkeypatch.setattr(fv, "_read_allocations", drift)
    with pytest.raises(ac.ComponentInspectionError, match="CloudPolicyError"):
        inspect(bundle)
    monkeypatch.undo()
    assert changed and historical.is_symlink() and target.read_bytes() == before and not bundle["out"].exists()


def write_geometry_inputs(data):
    """Materialize exact captured actual-producer bytes; refresh graph file pins only."""
    capture = data["captured"]
    data["candidate"].write_bytes(capture["manifest_raw"])
    for name, raw in capture["payloads"].items():
        path = data["candidate"].parent / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    data["binding"].write_bytes(capture["binding_raw"])
    data["graph"]["source_s01_manifest_sha256"] = sha256_file(data["candidate"])
    refresh(data)


@pytest.fixture
def geometry_bundle(geometry_source, tmp_path, monkeypatch, request):
    monkeypatch.setattr(stage_start, "git_state", lambda *a, **kw: {"commit": "a" * 40, "dirty": False})
    capture = geometry_source(getattr(request, "param", "base"))
    inputs = tmp_path / "geometry-inputs"
    candidate = inputs / "s01" / "B_padchest_gr.manifest.json"
    candidate.parent.mkdir(parents=True)
    binding = inputs / "explicit-source-binding.json"
    graph = {"schema": ac.GRAPH_SCHEMA, "scope": ac.SCOPE,
             "source_s01_manifest_sha256": "a" * 64, "artifacts": [
                 {"id": "candidate", "role": "s01_candidate", "path": str(candidate),
                  "sha256": "a" * 64, "bytes": 1, "depends_on": []},
                 {"id": "binding", "role": "s01_source_binding", "path": str(binding),
                  "sha256": "a" * 64, "bytes": 1, "depends_on": ["candidate"]}]}
    data = {"captured": capture, "inputs": inputs, "candidate": candidate, "binding": binding, "graph": graph,
            "graph_path": inputs / "graph.json", "out": tmp_path / "geometry-inspection.json"}
    write_geometry_inputs(data)
    return data


def geometry_cli(data):
    return cli.main(["S03", "--run-id", "synthetic-native-geometry", "--inspect-components", str(data["graph_path"]),
                     "--out", str(data["out"])])


def geometry_input_bytes(data):
    return {path.relative_to(data["inputs"]): path.read_bytes() for path in data["inputs"].rglob("*") if path.is_file()}


@pytest.mark.parametrize("geometry_bundle", ["base", "mixed", "unlocalized", "qc", "conflict"], indirect=True)
def test_optional_geometry_role_runs_actual_producer_bytes_through_single_cli_without_admission(geometry_bundle, capsys):
    data = geometry_bundle
    before = geometry_input_bytes(data)
    assert geometry_cli(data) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["component_counts"] == {"s01_candidate": 1, "s01_source_binding": 1}
    report = json.loads(data["out"].read_bytes())
    assert report["schema"] == ac.INSPECTION_SCHEMA and report["status"] == "COMPONENTS_INSPECTED_ACCEPTANCE_PENDING"
    assert all(report[name] is False for name in (
        "analysis_eligible", "upload_authorized", "real_input_admission", "historical_reference_authenticated",
        "component_producer_identity_authenticated", "manual_QC_verified", "S02_on_the_fly_acceptance_verified",
        "full_stage_provenance_verified"))
    assert report["remaining_requirements"] == list(ac.REMAINING)
    assert sorted((entry["role"], entry["sha256"], entry["bytes"]) for entry in report["components"]) == sorted(
        (node["role"], node["sha256"], node["bytes"]) for node in data["graph"]["artifacts"])
    assert str(data["inputs"]) not in json.dumps(report) and "padchest_gr/synthetic" not in json.dumps(report)
    assert geometry_input_bytes(data) == before


def test_absent_optional_role_preserves_legacy_reads_and_does_not_open_binding_or_reference(geometry_bundle, monkeypatch):
    data = geometry_bundle
    data["graph"]["artifacts"] = [component(data, "s01_candidate")]
    save(data["graph_path"], data["graph"])
    forbid_component_access(monkeypatch, {data["binding"], data["candidate"].parent / geometry_tests.REFERENCE})
    assert geometry_cli(data) == 0
    report = json.loads(data["out"].read_bytes())
    assert report["component_counts"] == {"s01_candidate": 1} and report["real_input_admission"] is False


def test_binding_node_may_precede_candidate_but_source_scope_gate_still_runs_first(geometry_bundle, monkeypatch):
    data = geometry_bundle
    data["graph"]["artifacts"].reverse()
    manifest = json.loads(data["captured"]["manifest_raw"])
    manifest["partition_files"]["validation_gate"] = manifest["partition_files"]["train"]
    data["captured"]["manifest_raw"] = geometry_tests.encoded(manifest)
    write_geometry_inputs(data)
    hits = []
    forbid_component_access(monkeypatch, {data["binding"], *(data["candidate"].parent / name
                                                           for name in geometry_tests.PAYLOADS)}, hits)
    assert geometry_cli(data) == cli.EXIT_REFUSED
    assert hits == [] and not data["out"].exists()


def test_reversed_optional_component_order_remains_valid(geometry_bundle):
    data = geometry_bundle
    data["graph"]["artifacts"].reverse()
    save(data["graph_path"], data["graph"])
    assert geometry_cli(data) == 0


@pytest.mark.parametrize("mutation", ["duplicate", "missing_dependency", "extra_root"])
def test_optional_role_retains_exact_graph_closure_before_component_access(geometry_bundle, monkeypatch, mutation):
    data = geometry_bundle
    node = component(data, "s01_source_binding")
    if mutation == "duplicate":
        duplicate = copy.deepcopy(node)
        duplicate["id"] = "second_binding"
        duplicate["path"] = str(data["inputs"] / "not-read.json")
        data["graph"]["artifacts"].append(duplicate)
    elif mutation == "missing_dependency":
        node["depends_on"] = []
    else:
        node["source_root"] = str(data["inputs"])
    save(data["graph_path"], data["graph"])
    hits = []
    forbid_component_access(monkeypatch, {data["candidate"], data["binding"]}, hits)
    assert geometry_cli(data) == cli.EXIT_REFUSED
    assert hits == [] and not data["out"].exists()


@pytest.mark.parametrize("mutation", ["node_hash", "node_size", "raw_binding", "canonical_binding", "contract_hash",
                                       "version", "head_policy", "scope", "core_vocabulary"])
def test_optional_binding_claims_refuse_before_any_payload_or_output_allocation(geometry_bundle, monkeypatch, mutation):
    data = geometry_bundle
    capture = data["captured"]
    original = json.loads(capture["manifest_raw"])
    if mutation in {"canonical_binding", "contract_hash", "version", "scope", "core_vocabulary"}:
        binding = json.loads(capture["binding_raw"])
        if mutation in {"canonical_binding", "contract_hash"}:
            binding["runtime"]["training_source_contract"]["split_index"]["sha256"] = sha256_json({"synthetic": "different index"})
        elif mutation == "version":
            binding["runtime"]["dataset_version"] = "different-synthetic-release"
        elif mutation == "scope":
            binding["runtime"]["training_source_contract"]["scope"] = "validation_gate"
        else:
            binding["runtime"]["core_label_tokens"] = ["consolidation"]
        geometry_tests.rebind(capture, binding)
        manifest = json.loads(capture["manifest_raw"])
        if mutation == "canonical_binding":
            manifest["publication_identity"]["source_binding_content_sha256"] = original["publication_identity"]["source_binding_content_sha256"]
        elif mutation == "contract_hash":
            manifest["training_source_contract_sha256"] = original["training_source_contract_sha256"]
        manifest["publication_identity_sha256"] = sha256_json(manifest["publication_identity"])
        capture["manifest_raw"] = geometry_tests.encoded(manifest)
    elif mutation == "head_policy":
        config = json.loads(capture["payloads"][geometry_tests.CONFIG])
        config["head_selection_policy"]["min_positive_train_studies"] += 1
        config["head_selection_policy_sha256"] = sha256_json(config["head_selection_policy"])
        capture["payloads"][geometry_tests.CONFIG] = geometry_tests.encoded(config)
        geometry_tests.refresh(capture)
    elif mutation == "raw_binding":
        capture["binding_raw"] += b"\n"
    write_geometry_inputs(data)
    node = component(data, "s01_source_binding")
    if mutation == "node_hash":
        node["sha256"] = sha256_json({"synthetic": "different binding"})
    elif mutation == "node_size":
        node["bytes"] += 1
    save(data["graph_path"], data["graph"])
    before = geometry_input_bytes(data)
    hits, allocation = [], []
    forbid_component_access(monkeypatch, {data["candidate"].parent / name for name in geometry_tests.PAYLOADS
                                        if name != geometry_tests.CONFIG}, hits)
    def allocate(*args, **kwargs):
        allocation.append("temporary allocated")
        raise AssertionError("output allocated before binding refusal")
    monkeypatch.setattr(ac.tempfile, "mkstemp", allocate)
    assert geometry_cli(data) == cli.EXIT_REFUSED
    assert hits == allocation == [] and not data["out"].exists()
    monkeypatch.undo()
    assert geometry_input_bytes(data) == before


@pytest.mark.parametrize("mutation", ["relative", "dotdot", "sealed", "symlink", "parent_symlink", "not_json"])
def test_optional_binding_path_refuses_before_access_and_preserves_target(geometry_bundle, monkeypatch, mutation):
    data = geometry_bundle
    node = component(data, "s01_source_binding")
    target, raw = data["binding"], data["binding"].read_bytes()
    blocked = {target}
    if mutation == "relative":
        node["path"] = target.name
    elif mutation == "dotdot":
        node["path"] = str(target.parent / "unused" / ".." / target.name)
    elif mutation == "sealed":
        moved = data["inputs"] / "TeSt" / target.name
        moved.parent.mkdir()
        moved.write_bytes(raw)
        node["path"] = str(moved)
        blocked.add(moved)
    elif mutation == "symlink":
        alias = target.with_name("binding-alias.json")
        alias.symlink_to(target)
        node["path"] = str(alias)
        blocked.add(alias)
    elif mutation == "parent_symlink":
        alias = target.parent / "linked-parent"
        alias.symlink_to(target.parent, target_is_directory=True)
        node["path"] = str(alias / target.name)
        blocked.add(alias / target.name)
    else:
        moved = target.with_suffix(".bin")
        moved.write_bytes(raw)
        node["path"] = str(moved)
        blocked.add(moved)
    save(data["graph_path"], data["graph"])
    blocked.update(data["candidate"].parent / name for name in geometry_tests.PAYLOADS if name != geometry_tests.CONFIG)
    hits = []
    forbid_component_access(monkeypatch, blocked, hits)
    assert geometry_cli(data) == cli.EXIT_REFUSED
    assert hits == [] and not data["out"].exists()
    monkeypatch.undo()
    assert target.read_bytes() == raw


@pytest.mark.parametrize("geometry_bundle,mutation", [("base", "row_order"), ("mixed", "mixed_positive")],
                         indirect=["geometry_bundle"])
def test_hash_consistent_reference_damage_refuses_through_cli_without_output(geometry_bundle, mutation):
    data = geometry_bundle
    capture = data["captured"]
    def damage(rows):
        if mutation == "row_order":
            rows.reverse()
        else:
            records = [json.loads(line) for line in capture["payloads"][geometry_tests.NORMALIZED].splitlines()]
            rows[0].update(box_state="OBSERVED", official_boxes=records[0]["findings"][0]["boxes"])
    geometry_tests.replace_table(capture, geometry_tests.REFERENCE, damage)
    write_geometry_inputs(data)
    before = geometry_input_bytes(data)
    assert geometry_cli(data) == cli.EXIT_REFUSED
    assert not data["out"].exists() and geometry_input_bytes(data) == before


@pytest.mark.parametrize("name", ["binding", "reference"])
def test_optional_geometry_inputs_are_rechecked_before_publication_without_repair(geometry_bundle, monkeypatch, name):
    data = geometry_bundle
    target = data["binding"] if name == "binding" else data["candidate"].parent / geometry_tests.REFERENCE
    raw = target.read_bytes()
    before = geometry_input_bytes(data)
    publish = ac._publish_new
    def changed(path, report, verify):
        target.write_bytes(raw + b"synthetic preserved drift")
        return publish(path, report, verify)
    monkeypatch.setattr(ac, "_publish_new", changed)
    assert geometry_cli(data) == cli.EXIT_REFUSED
    assert not data["out"].exists() and target.read_bytes() == raw + b"synthetic preserved drift"
    after = geometry_input_bytes(data)
    key = target.relative_to(data["inputs"])
    assert {k: v for k, v in after.items() if k != key} == {k: v for k, v in before.items() if k != key}


@pytest.mark.parametrize("index,state", [(0, "UNCERTAIN"), (0, "CONFLICT"), (1, "UNCERTAIN"), (1, "CONFLICT")])
def test_optional_geometry_cli_refuses_crosslinked_false_endpoint_demotion_without_output(
        geometry_bundle, index, state, capsys):
    data = geometry_bundle
    geometry_tests.relabel_core_capture(data["captured"], index, state)
    write_geometry_inputs(data)
    before = geometry_input_bytes(data)
    assert geometry_cli(data) == cli.EXIT_REFUSED
    assert not data["out"].exists() and geometry_input_bytes(data) == before
    public = capsys.readouterr().out
    assert "padchest_gr/synthetic" not in public and str(data["inputs"]) not in public
