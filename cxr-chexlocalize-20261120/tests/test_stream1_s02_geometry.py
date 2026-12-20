"""Actual synthetic S01/S02 producers; captured geometry/exclusion consistency only."""
from __future__ import annotations

import copy
import csv
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import test_stream1_acceptance_components as component_tests
import test_stream1_detector_geometry as native_tests
from PIL import Image
from test_stream1_padchest_adapter import receipt
from test_stream1_padchest_adapter import release_fixture as source_release

from cxr_audit import cli
from cxr_audit.data import padchest_canvas as pc
from cxr_audit.data import s02_geometry as sg
from cxr_audit.provenance import acceptance_components as ac
from cxr_audit.provenance import stage_start
from cxr_audit.provenance.hashing import hash_ids, sha256_file, sha256_json

release_fixture = source_release
geometry_source = native_tests.produced


def save(path, document):
    path.write_bytes(native_tests.encoded(document))


def node(key, role, path, dependencies=()):
    return {"id": key, "role": role, "path": str(path), "sha256": sha256_file(path),
            "bytes": path.stat().st_size, "depends_on": list(dependencies)}


@pytest.fixture
def canvas_bundle(release_fixture, geometry_source, tmp_path, monkeypatch, request):
    monkeypatch.setattr(stage_start, "git_state", lambda *a, **kw: {"commit": "a" * 40, "dirty": False})
    scenario = getattr(request, "param", "base")
    image_root, binding_path, binding = release_fixture
    frames = json.loads((image_root / "images.json").read_bytes())
    for i, (frame, (width, height)) in enumerate(zip(frames, [(17, 11), (13, 19), (5, 9)], strict=True)):
        if scenario == "qc" and i == 0:
            width, height = 10, 10  # Existing native fixture's constant-image scenario.
        array = (np.zeros((height, width), dtype=np.uint16) if scenario == "all_excluded" else
                 np.arange(height * width, dtype=np.uint16).reshape(height, width) + i)
        image = image_root / frame["image_id"]
        Image.fromarray(array).save(image)
        frame.update(width=width, height=height, source=receipt(image, image_root))
    save(image_root / "images.json", frames)
    binding["runtime"]["image_manifest"] = receipt(image_root / "images.json", image_root)
    save(binding_path, binding)
    native_scenario = "base" if scenario == "all_excluded" else scenario
    captured = geometry_source(native_scenario)
    candidate = tmp_path / ("built-" + native_scenario) / "B_padchest_gr.manifest.json"
    cache_root = tmp_path / "s02"
    cache = pc.build_padchest_cache(
        source_manifest=candidate, data_root=image_root, out=cache_root, shard_size=2,
        code_execution=stage_start.CodeExecution("S02", "synthetic-geometry-cache", "a" * 40))
    artifacts = [node("candidate", "s01_candidate", candidate),
                 node("binding", "s01_source_binding", binding_path, ["candidate"]),
                 node("identity", "s02_identity", cache_root / "identity.json", ["candidate"])]
    units = []
    for index, unit in enumerate(cache["units"]):
        key = f"unit_{index}"
        units.append(key)
        artifacts.append(node(key, "s02_unit", cache_root / unit["directory"] / "receipt.json", ["identity"]))
    artifacts.append(node("execution", "s02_execution", cache_root / cache["execution_receipt"]["path"], ["identity", *units]))
    artifacts.append(node("cache", "s02_manifest", cache_root / "manifest.json", ["candidate", "identity", "execution", *units]))
    graph = {"schema": ac.GRAPH_SCHEMA, "scope": ac.SCOPE,
             "source_s01_manifest_sha256": sha256_file(candidate), "artifacts": artifacts}
    graph_path = tmp_path / "graph.json"
    save(graph_path, graph)
    return {"graph": graph, "graph_path": graph_path, "candidate": candidate, "image_root": image_root,
            "binding": binding_path, "cache": cache_root, "captured": captured, "out": tmp_path / "inspection.json"}


def invoke(data):
    return cli.main(["S03", "--run-id", "synthetic-s02-geometry", "--inspect-components", str(data["graph_path"]),
                     "--out", str(data["out"])])


def checker(data):
    capture = data["captured"]
    return sg.S02GeometryInspection(
        manifest_raw=capture["manifest_raw"], normalized_raw=capture["payloads"][native_tests.NORMALIZED],
        reference_raw=capture["payloads"][native_tests.REFERENCE], identity_raw=(data["cache"] / "identity.json").read_bytes(),
        preprocessing_sha256=sha256_file(pc.canvas.__file__), adapter_sha256=sha256_file(pc.__file__))


def unit_bytes(data, index):
    path = data["cache"] / f"shard-{index:06d}"
    return {"receipt_raw": (path / "receipt.json").read_bytes(), "rows_raw": (path / "rows.csv").read_bytes(),
            "geometry_raw": (path / "geometry.parquet").read_bytes()}


def inspect_pure(data):
    inspected = checker(data)
    for index in range(2):
        inspected.inspect_unit(**unit_bytes(data, index))
    return inspected.finish((data["cache"] / "manifest.json").read_bytes())


def rebind_cache(data, *, update_identities=True):
    """Refresh actual byte/source links; malformed semantics cannot rely on stale hashes."""
    identity = json.loads((data["cache"] / "identity.json").read_bytes())
    units = []
    for entry in data["graph"]["artifacts"]:
        if entry["role"] != "s02_unit":
            continue
        path = Path(entry["path"])
        document = json.loads(path.read_bytes())
        if update_identities:
            document["identity"]["cache_identity_sha256"] = sha256_json(identity)
        document["files"] = {name: sha256_file(path.parent / name) for name in document["files"]}
        table = pq.ParquetFile(path.parent / "geometry.parquet").read()
        document["ordered_row_sha256"] = hash_ids(table["sample_id"].to_pylist())
        save(path, document)
        units.append({"directory": path.parent.name, "receipt_sha256": sha256_file(path),
                      "included": document["included"], "excluded": len(document["excluded"])})
    units.sort(key=lambda unit: unit["directory"])
    execution = component_tests.component(data, "s02_execution")
    session = json.loads(Path(execution["path"]).read_bytes())
    session.update(cache_identity_sha256=sha256_json(identity), units=units)
    session_path = data["cache"] / "executions" / (sha256_json(session) + ".json")
    save(session_path, session)
    execution["path"] = str(session_path)
    manifest_path = data["cache"] / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    manifest.update(identity_sha256=sha256_json(identity), units=units,
                    included=sum(unit["included"] for unit in units), excluded=sum(unit["excluded"] for unit in units),
                    execution_receipt={"path": session_path.relative_to(data["cache"]).as_posix(), "sha256": sha256_file(session_path)})
    save(manifest_path, manifest)
    component_tests.refresh(data)


def mutate_geometry(data, mutation):
    folder = data["cache"] / "shard-000000"
    table = pq.ParquetFile(folder / "geometry.parquet").read()
    rows, schema = table.to_pylist(), table.schema
    if mutation == "cross_row":
        rows[0]["sample_id"] = rows[1]["sample_id"]
    elif mutation == "source_position":
        rows[0]["source_row"] = 2
    elif mutation == "row_order":
        rows.reverse()
        for offset, row in enumerate(rows):
            row["offset"] = offset
    elif mutation == "scale_y":
        rows[0]["scale_y"] = rows[0]["scale_x"]
    elif mutation == "padding":
        rows[0]["pad_y"] += 1
    elif mutation == "rounded_size":
        rows[0]["canvas_h"] += 1
    elif mutation == "metadata":
        schema = schema.with_metadata({b"unexpected": b"synthetic metadata"})
    elif mutation == "null":
        rows[0]["p_lo"] = None
    elif mutation == "nonfinite":
        rows[0]["scale_y"] = float("nan")
    else:
        raise AssertionError("unknown synthetic geometry mutation")
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), folder / "geometry.parquet")
    with (folder / "rows.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, sg.KEYS, lineterminator="\n")
        writer.writeheader()
        writer.writerows({key: row[key] for key in sg.KEYS} for row in rows)
    rebind_cache(data)


@pytest.mark.parametrize("canvas_bundle", ["base", "mixed", "unlocalized", "conflict", "qc", "all_excluded"], indirect=True)
def test_actual_producers_join_through_existing_cli_and_keep_every_hold(canvas_bundle, capsys, monkeypatch):
    data = canvas_bundle
    before = {path: path.read_bytes() for root in (data["candidate"].parent, data["cache"])
              for path in root.rglob("*") if path.is_file()}
    # The source image/annotation/mask paths are deliberately inaccessible to inspection.
    blocked = {path for path in data["image_root"].rglob("*") if path.is_file()}
    component_tests.forbid_component_access(monkeypatch, blocked)
    assert invoke(data) == 0
    report = json.loads(data["out"].read_bytes())
    summary = json.loads(capsys.readouterr().out)
    assert report["schema"] == ac.INSPECTION_SCHEMA and summary["component_counts"]["s02_manifest"] == 1
    assert report["remaining_requirements"] == list(ac.REMAINING)
    assert all(report[key] is False for key in (
        "analysis_eligible", "upload_authorized", "real_input_admission", "historical_reference_authenticated",
        "component_producer_identity_authenticated", "manual_QC_verified", "S02_on_the_fly_acceptance_verified",
        "full_stage_provenance_verified"))
    assert "padchest_gr/synthetic" not in json.dumps(report) and str(data["cache"]) not in json.dumps(report)
    assert all(path.read_bytes() == raw for path, raw in before.items())


@pytest.mark.parametrize("canvas_bundle", ["base", "mixed", "unlocalized", "conflict", "qc", "all_excluded"], indirect=True)
def test_native_states_and_exclusions_survive_transient_derivation(canvas_bundle):
    data = canvas_bundle
    result = inspect_pure(data)
    native = native_tests.table(data["captured"], native_tests.REFERENCE).to_pylist()
    assert result["source_rows"] == 3
    excluded_positions = {row["source_row"] for i in range(2)
                          for row in json.loads(unit_bytes(data, i)["receipt_raw"])["excluded"]}
    for state in sg.STATES:
        assert result["retained_box_states"].get(state, 0) == sum(
            row["box_state"] == state and i not in excluded_positions for i, row in enumerate(native))
        assert result["excluded_box_states"].get(state, 0) == sum(
            row["box_state"] == state and i in excluded_positions for i, row in enumerate(native))
    assert result["included"] + result["excluded"] == 3 and result["real_input_admission"] is False
    assert result["transient_canvas_boxes"] == sum(len(row["official_boxes"] or []) for i, row in enumerate(native)
                                                   if i not in excluded_positions)
    assert all(result[key] is False for key in ("analysis_eligible", "upload_authorized", "manual_QC_verified",
                                               "S02_on_the_fly_acceptance_verified", "transport_geometry_verified",
                                               "original_source_authenticated"))


@pytest.mark.parametrize("canvas_bundle", ["base", "precision"], indirect=True)
def test_actual_odd_dimensions_use_two_factors_and_preserve_float64_boxes(canvas_bundle, monkeypatch):
    data = canvas_bundle
    transformed, original = [], sg._canvas_boxes
    def record(reference, geometry):
        boxes = original(reference, geometry)
        transformed.append((copy.deepcopy(reference), copy.deepcopy(geometry), boxes))
        return boxes
    monkeypatch.setattr(sg, "_canvas_boxes", record)
    inspect_pure(data)
    ref, geom, boxes = transformed[0]
    assert geom["scale_x"] != geom["scale_y"]
    assert geom["canvas_w"] == 512 and geom["canvas_h"] == 331 and geom["pad_y"] == 90
    # Independent existing renderer confirms per-row dimensions/padding on a synthetic array.
    _, actual = pc.canvas.to_canvas(np.arange(17 * 11, dtype=np.uint16).reshape(11, 17))
    native = ref["official_boxes"][0]
    expected = [native[0] * actual["scale_x"] + actual["pad_x"], native[1] * actual["scale_y"] + actual["pad_y"],
                native[2] * actual["scale_x"] + actual["pad_x"], native[3] * actual["scale_y"] + actual["pad_y"]]
    assert boxes == [expected] and boxes[0] != [float(np.float32(value)) for value in expected]
    assert transformed[1][2] == transformed[2][2] == []  # Complete observed negatives remain empty.


@pytest.mark.parametrize("mutation", ["cross_row", "source_position", "row_order", "scale_y", "padding", "rounded_size",
                                       "metadata", "null", "nonfinite"])
def test_hash_consistent_geometry_mutations_refuse_without_output(canvas_bundle, mutation, capsys):
    data = canvas_bundle
    mutate_geometry(data, mutation)
    before = {path: path.read_bytes() for path in data["cache"].rglob("*") if path.is_file()}
    with pytest.raises(sg.S02GeometryError):
        inspect_pure(data)
    assert invoke(data) == cli.EXIT_REFUSED and not data["out"].exists()
    text = capsys.readouterr().err
    assert "padchest_gr/synthetic" not in text and str(data["cache"]) not in text
    assert all(path.read_bytes() == raw for path, raw in before.items())


@pytest.mark.parametrize("canvas_bundle", ["qc"], indirect=True)
@pytest.mark.parametrize("mutation", ["cross_row", "duplicate", "missing", "reason", "other_cache"])
def test_hash_consistent_exclusion_or_receipt_mutation_refuses(canvas_bundle, mutation):
    data = canvas_bundle
    path = data["cache"] / "shard-000000" / "receipt.json"
    document = json.loads(path.read_bytes())
    assert document["excluded"][0]["source_row"] == 0
    if mutation == "cross_row":
        records = [json.loads(line) for line in data["captured"]["payloads"][native_tests.NORMALIZED].splitlines()]
        document["excluded"][0]["sample_id"] = records[2]["meta"]["sample_id"]
    elif mutation == "duplicate":
        document["excluded"].append(copy.deepcopy(document["excluded"][0]))
    elif mutation == "missing":
        document["excluded"].clear()
    elif mutation == "reason":
        document["excluded"][0]["reason"] = "INVENTED_REASON"
    else:
        document["identity"]["cache_identity_sha256"] = "b" * 64
    save(path, document)
    rebind_cache(data, update_identities=mutation != "other_cache")
    with pytest.raises(sg.S02GeometryError):
        inspect_pure(data)
    assert invoke(data) == cli.EXIT_REFUSED and not data["out"].exists()


@pytest.mark.parametrize("field,value", [("preprocessing_sha256", "b" * 64), ("adapter_sha256", "c" * 64),
                                          ("percentiles", [1.0, 99.0]), ("canvas", 480)])
def test_relinked_wrong_producer_contract_refuses_before_unit_payload_access(canvas_bundle, monkeypatch, field, value):
    data = canvas_bundle
    path = data["cache"] / "identity.json"
    identity = json.loads(path.read_bytes())
    identity[field] = value
    save(path, identity)
    rebind_cache(data)
    blocked = {path for path in data["cache"].rglob("*") if path.name in {"canvases.npy", "rows.csv", "geometry.parquet"}}
    hits = []
    component_tests.forbid_component_access(monkeypatch, blocked, hits)
    assert invoke(data) == cli.EXIT_REFUSED
    assert hits == [] and not data["out"].exists()


def test_manifest_cannot_relink_an_uninspected_receipt_or_partial_source(canvas_bundle):
    data = canvas_bundle
    inspected = checker(data)
    inspected.inspect_unit(**unit_bytes(data, 0))
    raw = (data["cache"] / "manifest.json").read_bytes()
    with pytest.raises(sg.S02GeometryError, match="every exact source unit"):
        inspected.finish(raw)
    inspected.inspect_unit(**unit_bytes(data, 1))
    manifest = json.loads(raw)
    manifest["units"][0]["receipt_sha256"] = "c" * 64
    with pytest.raises(sg.S02GeometryError, match="exact unit inventory"):
        inspected.finish(native_tests.encoded(manifest))


@pytest.mark.parametrize("omitted", ["s01_source_binding", "s02_manifest"])
def test_omitted_conjunction_keeps_legacy_capture_reads(canvas_bundle, monkeypatch, omitted):
    data = canvas_bundle
    data["graph"]["artifacts"] = [entry for entry in data["graph"]["artifacts"] if entry["role"] != omitted]
    save(data["graph_path"], data["graph"])
    reads, original = [], ac._Snapshot.capture
    def capture(self, path, **kwargs):
        reads.append((Path(path), kwargs.get("decode", False)))
        return original(self, path, **kwargs)
    monkeypatch.setattr(ac._Snapshot, "capture", capture)
    def unexpected(*args, **kwargs):
        raise AssertionError("new joined inspector ran without both roles")
    monkeypatch.setattr(sg.S02GeometryInspection, "__init__", unexpected)
    if omitted == "s01_source_binding":
        component_tests.forbid_component_access(monkeypatch, {data["binding"], data["candidate"].parent / native_tests.REFERENCE})
    assert invoke(data) == 0
    assert not any(raw for path, raw in reads if path.name in {"rows.csv", "geometry.parquet"})
    assert not any(path in {Path(pc.__file__), Path(pc.canvas.__file__)} for path, _ in reads)


def test_swapped_then_restored_path_does_not_replace_captured_geometry_bytes(canvas_bundle, monkeypatch):
    data = canvas_bundle
    path = data["cache"] / "shard-000000" / "geometry.parquet"
    before = path.read_bytes()
    table = pq.ParquetFile(pa.BufferReader(before)).read()
    rows = table.to_pylist()
    rows[0]["pad_y"] += 9
    buffer = pa.BufferOutputStream()
    pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), buffer)
    swapped = buffer.getvalue().to_pybytes()
    original, hits = sg._table, []
    def parse(raw, **kwargs):
        if raw != before:
            return original(raw, **kwargs)
        path.write_bytes(swapped)
        hits.append(True)
        try:
            return original(raw, **kwargs)
        finally:
            path.write_bytes(before)
    monkeypatch.setattr(sg, "_table", parse)
    assert invoke(data) == 0 and hits == [True] and path.read_bytes() == before


@pytest.mark.parametrize("name", ["rows.csv", "geometry.parquet"])
def test_new_captured_buffers_still_recheck_path_drift_before_publication(canvas_bundle, monkeypatch, name):
    data = canvas_bundle
    path = data["cache"] / "shard-000000" / name
    before, publish = path.read_bytes(), ac._publish_new
    def drift(out, report, verify):
        path.write_bytes(before + b"synthetic preserved drift")
        return publish(out, report, verify)
    monkeypatch.setattr(ac, "_publish_new", drift)
    assert invoke(data) == cli.EXIT_REFUSED and not data["out"].exists()
    assert path.read_bytes() == before + b"synthetic preserved drift"


def test_declared_sealed_cache_path_still_refuses_before_any_access(canvas_bundle, monkeypatch):
    data = canvas_bundle
    original = data["cache"]
    moved = original.parent / "TeSt" / "cache"
    moved.parent.mkdir()
    original.rename(moved)
    for entry in data["graph"]["artifacts"]:
        if entry["role"].startswith("s02_"):
            entry["path"] = str(moved / Path(entry["path"]).relative_to(original))
    save(data["graph_path"], data["graph"])
    hits = []
    component_tests.forbid_component_access(monkeypatch, {path for path in moved.rglob("*") if path.is_file()}, hits)
    assert invoke(data) == cli.EXIT_REFUSED and hits == [] and not data["out"].exists()
