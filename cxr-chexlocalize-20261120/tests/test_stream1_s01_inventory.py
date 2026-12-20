"""Bound Bv2 and 98-cell provenance closure using actual synthetic S01 producers."""
import copy
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import test_stream1_acceptance_components as component_tests
from test_stream1_head_support import source_only_graph
from test_stream1_padchest_adapter import release_fixture as source_release
from test_stream1_qc_panels import render_fixture

from cxr_audit import config as configuration
from cxr_audit.data.padchest_gr import load_release
from cxr_audit.data.padchest_tables import build_training_tables
from cxr_audit.data.s01_inventory import S01InventoryError, verify_s01_inventory
from cxr_audit.provenance import acceptance_components as ac
from cxr_audit.provenance.hashing import sha256_file
from cxr_audit.semantics.registry import allowed_evidence, load_registry

release_fixture = source_release
bundle = component_tests.bundle


def read_built(root):
    def doc(name):
        return json.loads((root / name).read_text(encoding="utf-8"))
    return {"manifest": doc("B_padchest_gr.manifest.json"), "config": doc("B_padchest_gr.config.json"),
            "schema_document": doc("B_padchest_gr.schema.json"),
            "records": [json.loads(line) for line in (root / "normalized_padchest_gr_train.jsonl").read_text().splitlines()],
            "table": pq.read_table(root / "train/B_padchest_gr.parquet"),
            "provenance": pq.read_table(root / "B_padchest_gr.provenance.parquet"), "registry": load_registry()}


def verify(data):
    return verify_s01_inventory(**data)


def rows_mutated(data, name, mutate):
    rows = data[name].to_pylist()
    mutate(rows)
    data[name] = pa.Table.from_pylist(rows, schema=data[name].schema)


@pytest.fixture
def built(release_fixture, tmp_path):
    image_root, binding, _ = release_fixture
    root = tmp_path / "candidate"
    build_training_tables(load_release(binding, root=image_root), root)
    return root, read_built(root)


def test_actual_producer_has_248_columns_and_98_lineage_cells_per_included_study(built):
    root, data = built
    before = {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    assert verify(data) == {"rows": 3, "B_columns": 248, "provenance_cells": 3 * 98}
    # Derived mask fields are not direct normalized meta, including actual False versus absent/None.
    assert "mask_available" not in data["records"][0]["meta"]
    assert data["table"]["mask_available"].to_pylist() == [False] * 3
    assert before == {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    assert data["manifest"]["status"] == "BUILT_NOT_YET_ANALYSIS_ELIGIBLE"


@pytest.mark.parametrize("name,value", [("mask_available", True), ("mask_available", None),
                                       ("mask_dice_rca_mean", 0.6), ("mask_qc_pass", True), ("mask_ctr_proxy", 0.2)])
def test_no_mask_record_requires_all_four_producer_defaults(built, name, value):
    _, data = built
    rows_mutated(data, "table", lambda rows: rows[0].update({name: value}))
    with pytest.raises(S01InventoryError, match="mask"):
        verify(data)


@pytest.fixture
def masked(tmp_path):
    image_root, binding = render_fixture(tmp_path)
    root = tmp_path / "masked-candidate"
    build_training_tables(load_release(binding, root=image_root), root)
    return read_built(root)


def test_actual_mask_producer_binds_presence_and_dice_without_claiming_geometry_or_qc(masked):
    data = masked
    assert verify(data) == {"rows": 2, "B_columns": 248, "provenance_cells": 196}
    assert data["table"]["mask_available"].to_pylist() == [True, False]
    assert data["table"]["mask_dice_rca_mean"].to_pylist() == [0.6, None]
    assert not {"left", "right", "heart"} & data["records"][0]["mask_record"].keys()
    # Typed stored QC/CTR are deliberately not rederived from the array-free ledger.
    rows_mutated(data, "table", lambda rows: rows[0].update(mask_qc_pass=True, mask_ctr_proxy=0.2))
    assert verify(data)["provenance_cells"] == 196


@pytest.mark.parametrize("mutation", ["presence", "dice", "null_dice", "missing_dice", "malformed_record"])
def test_stored_mask_presence_and_dice_must_match_the_normalized_record(masked, mutation):
    if mutation == "presence":
        rows_mutated(masked, "table", lambda rows: rows[0].update(mask_available=False))
    elif mutation in {"dice", "null_dice"}:
        rows_mutated(masked, "table", lambda rows: rows[0].update(mask_dice_rca_mean=None if mutation == "null_dice" else 0.8))
    elif mutation == "missing_dice":
        del masked["records"][0]["mask_record"]["dice_rca_mean"]
    else:
        masked["records"][0]["mask_record"] = []
    with pytest.raises(S01InventoryError, match="mask"):
        verify(masked)


@pytest.mark.parametrize("mutation", ["registry_hash", "config_registry", "binding", "split", "mask_policy", "schema_sidecar",
                                       "partition_count", "partition_order", "partition_bool", "dataset_version", "supported"])
def test_configuration_schema_and_partition_links_are_not_status_claims(built, mutation):
    _, data = built
    if mutation == "registry_hash":
        data["manifest"]["registry_sha256"] = "0" * 64
    elif mutation == "config_registry":
        data["config"]["registry_sha256"] = "0" * 64
    elif mutation == "binding":
        data["config"]["bindings_sha256"] = "0" * 64
    elif mutation == "split":
        data["config"]["split_config_sha256"] = "0" * 64
    elif mutation == "mask_policy":
        data["config"]["mask_policy"]["quality_threshold"] = 0.123
    elif mutation == "schema_sidecar":
        data["schema_document"]["fields"][0]["nullable"] = True
    elif mutation.startswith("partition"):
        entry = data["manifest"]["partition_files"]["train"]["B_padchest_gr.parquet"]
        entry["ordered_row_sha256" if mutation == "partition_order" else "rows"] = (
            "0" * 64 if mutation == "partition_order" else True if mutation == "partition_bool" else 4)
    elif mutation == "dataset_version":
        data["config"]["dataset_version"] = "different-synthetic-release"
    else:
        data["config"]["supported_features"] = []
    with pytest.raises(S01InventoryError):
        verify(data)


@pytest.mark.parametrize("mutation", ["unadmitted", "removed"])
def test_hash_consistent_supported_inventory_cannot_bless_an_absent_feature(built, mutation):
    _, data = built
    if mutation == "unadmitted":
        feature = next(f for f in data["registry"]["features"] if not allowed_evidence(f, "padchest_gr"))
        data["config"]["supported_features"].append(feature["name"])
    else:
        data["config"]["supported_features"].remove("opacity_core")
    for record in data["records"]:
        record["supported_features"] = list(data["config"]["supported_features"])
    with pytest.raises(S01InventoryError, match="inventory"):
        verify(data)


@pytest.mark.parametrize("mutation", ["column_order", "arrow_type", "arrow_metadata", "row_order", "required_null",
                                       "metadata", "enum", "nonfinite", "state", "state_null", "evidence", "unsupported"])
def test_b_schema_rows_metadata_and_cell_contract_are_checked(built, mutation):
    _, data = built
    if mutation == "column_order":
        data["table"] = data["table"].select(list(reversed(data["table"].column_names)))
    elif mutation == "arrow_type":
        table = data["table"]
        index = table.schema.get_field_index("box_n__value")
        data["table"] = table.set_column(index, "box_n__value", table["box_n__value"].cast(pa.float64()))
    elif mutation == "arrow_metadata":
        data["table"] = data["table"].replace_schema_metadata({b"registry_version": b"wrong"})
    elif mutation == "row_order":
        data["table"] = data["table"].take(pa.array([1, 0, 2]))
    elif mutation == "required_null":
        rows_mutated(data, "table", lambda rows: rows[0].update(patient_id=None))
    elif mutation == "metadata":
        rows_mutated(data, "table", lambda rows: rows[0].update(patient_id="padchest_gr/different"))
    elif mutation == "enum":
        rows_mutated(data, "table", lambda rows: rows[0].update(projection="INVALID_SYNTHETIC_VIEW"))
    elif mutation == "nonfinite":
        rows_mutated(data, "table", lambda rows: rows[0].update(mask_ctr_proxy=float("inf")))
    elif mutation == "state":
        rows_mutated(data, "table", lambda rows: rows[0].update(opacity_core__state="INVALID_SYNTHETIC_STATE"))
    elif mutation == "state_null":
        rows_mutated(data, "table", lambda rows: rows[0].update(opacity_core__value=None))
    elif mutation == "evidence":
        rows_mutated(data, "table", lambda rows: rows[0].update(opacity_core__evidence="E3_BOX_GEOMETRY"))
    else:
        feature = next(f for f in data["registry"]["features"] if not allowed_evidence(f, "padchest_gr"))
        value = True if feature["dtype"] == "bool" else 1
        rows_mutated(data, "table", lambda rows: rows[0].update({feature["name"] + "__state": "OBSERVED",
                                                                feature["name"] + "__value": value,
                                                                feature["name"] + "__evidence": "E5_UNSUPPORTED"}))
    with pytest.raises(S01InventoryError):
        verify(data)


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "foreign_sample", "foreign_feature", "wrong_type", "json",
                                       "duplicate_json", "nonfinite_json", "overflow_json", "state", "evidence", "algorithm", "source", "locator", "finding", "assertion_tiers", "mask_qc"])
def test_per_cell_lineage_inventory_and_crosslinks_are_independently_checked(built, mutation):
    _, data = built
    if mutation == "missing":
        data["provenance"] = data["provenance"].slice(1)
    elif mutation == "duplicate":
        rows_mutated(data, "provenance", lambda rows: rows.__setitem__(1, copy.deepcopy(rows[0])))
    elif mutation == "foreign_sample":
        rows_mutated(data, "provenance", lambda rows: rows[0].update(sample_id="padchest_gr/foreign"))
    elif mutation == "foreign_feature":
        rows_mutated(data, "provenance", lambda rows: rows[0].update(feature="not_in_registry"))
    elif mutation == "wrong_type":
        data["provenance"] = data["provenance"].append_column("extra", pa.array([1] * len(data["provenance"])))
    else:
        def mutate(rows):
            cell = next(row for row in rows if row["feature"] == "opacity_core")
            lineage = json.loads(cell["lineage_json"])
            if mutation == "json":
                cell["lineage_json"] = "{"
            elif mutation == "duplicate_json":
                cell["lineage_json"] = '{"state":"PRIVATE_SYNTHETIC_VALUE",' + cell["lineage_json"][1:]
            elif mutation in {"nonfinite_json", "overflow_json"}:
                cell["lineage_json"] = '{"untrusted":' + ("NaN" if mutation == "nonfinite_json" else "1e999") + ',' + cell["lineage_json"][1:]
            else:
                key = {"state": "state", "evidence": "evidence_tier", "algorithm": "algorithm_id",
                       "source": "source_refs", "locator": "annotation_locator", "finding": "finding_ids",
                       "assertion_tiers": "assertion_evidence_tiers", "mask_qc": "mask_qc"}[mutation]
                lineage[key] = [] if mutation == "source" else ["PRIVATE_SYNTHETIC_VALUE"] if mutation == "finding" else "PRIVATE_SYNTHETIC_VALUE"
                cell["lineage_json"] = json.dumps(lineage)
        rows_mutated(data, "provenance", mutate)
    with pytest.raises(S01InventoryError) as refused:
        verify(data)
    assert "PRIVATE_SYNTHETIC_VALUE" not in str(refused.value)


def test_source_reference_paths_are_compared_without_any_source_io(built):
    _, data = built
    for record in data["records"]:
        record["source_refs"][0]["path"] = "validation_gate/never-open.json"
    by_id = {record["meta"]["sample_id"]: record for record in data["records"]}
    def mutate(rows):
        for cell in rows:
            lineage = json.loads(cell["lineage_json"])
            lineage["source_refs"] = by_id[cell["sample_id"]]["source_refs"]
            cell["lineage_json"] = json.dumps(lineage)
    rows_mutated(data, "provenance", mutate)
    with patch.object(Path, "open", side_effect=AssertionError("source reference traversed")):
        assert verify(data)["provenance_cells"] == 294


@pytest.mark.parametrize("mutation", ["metadata", "state_null", "mask_defaults", "duplicate_lineage", "schema_sidecar"])
def test_hash_consistent_component_damage_cannot_hide_b_or_provenance_mismatch(bundle, mutation):
    manifest = copy.deepcopy(bundle["source"])
    root = bundle["candidate"].parent
    if mutation == "schema_sidecar":
        path = root / "B_padchest_gr.schema.json"
        doc = json.loads(path.read_text())
        doc["fields"][0]["nullable"] = True
        component_tests.save(path, doc)
    else:
        relative = "B_padchest_gr.provenance.parquet" if mutation == "duplicate_lineage" else "train/B_padchest_gr.parquet"
        path = root / relative
        table = pq.read_table(path)
        rows = table.to_pylist()
        if mutation == "duplicate_lineage":
            rows[1] = copy.deepcopy(rows[0])
        elif mutation == "metadata":
            rows[0]["patient_id"] = "padchest_gr/different"
        elif mutation == "mask_defaults":
            rows[0]["mask_qc_pass"] = True
        else:
            rows[0]["opacity_core__value"] = None
        pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), path)
    relative = path.relative_to(root).as_posix()
    manifest["files"][relative] = sha256_file(path)
    if relative.startswith("train/"):
        manifest["partition_files"]["train"][path.name]["sha256"] = sha256_file(path)
    source_only_graph(bundle, manifest)
    with pytest.raises(ac.ComponentInspectionError, match="S01InventoryError"):
        component_tests.inspect(bundle)
    assert not bundle["out"].exists()


def test_consumed_registry_bytes_are_checked_before_b_payload_open(bundle, monkeypatch):
    manifest = copy.deepcopy(bundle["source"])
    manifest["publication_identity"]["configuration_sources"]["registry/semantic_registry.yaml"] = "0" * 64
    source_only_graph(bundle, manifest)
    capture = ac._Snapshot.capture
    parquet_captures = []
    def guarded_capture(snapshot, path, **kwargs):
        assert path.name not in {"B_padchest_gr.parquet", "B_padchest_gr.provenance.parquet"}, "B captured before registry pin verified"
        if path.suffix == ".parquet":
            parquet_captures.append(path.name)
        return capture(snapshot, path, **kwargs)
    monkeypatch.setattr(ac._Snapshot, "capture", guarded_capture)
    with pytest.raises(ac.ComponentInspectionError, match="pinned hash"):
        component_tests.inspect(bundle)
    assert parquet_captures == ["Y_padchest_gr.parquet"]
    assert not bundle["out"].exists()


@pytest.mark.parametrize("name", ["B_padchest_gr.schema.json", "train/B_padchest_gr.parquet", "B_padchest_gr.provenance.parquet"])
def test_newly_consumed_inputs_are_rechecked_before_publication(bundle, monkeypatch, name):
    source_only_graph(bundle, bundle["source"])
    path = bundle["candidate"].parent / name
    before = path.read_bytes()
    original = ac._publish_new
    def drift(out, report, verify):
        path.write_bytes(before + b"SYNTHETIC_DRIFT")
        return original(out, report, verify)
    monkeypatch.setattr(ac, "_publish_new", drift)
    with pytest.raises(ac.ComponentInspectionError, match="pinned hash"):
        component_tests.inspect(bundle)
    assert path.read_bytes() == before + b"SYNTHETIC_DRIFT"
    assert not bundle["out"].exists()


@pytest.mark.parametrize("name", ["B_padchest_gr.schema.json", "train/B_padchest_gr.parquet", "B_padchest_gr.provenance.parquet"])
def test_newly_consumed_inputs_refuse_aliases_before_any_bytes_or_payload_open(bundle, monkeypatch, name):
    source_only_graph(bundle, bundle["source"])
    path = bundle["candidate"].parent / name
    before = path.read_bytes()
    target = path.with_name("original-" + path.name)
    path.rename(target)
    path.symlink_to(target)
    with monkeypatch.context() as guarded:
        component_tests.forbid_component_access(guarded, {path, target})
        with pytest.raises(ac.ComponentInspectionError):
            component_tests.inspect(bundle)
    assert path.is_symlink() and target.read_bytes() == before
    assert not bundle["out"].exists()


@pytest.mark.parametrize("state,tier", [("UNSUPPORTED", None), ("UNSUPPORTED", "E2_REPORT_REVIEWED"),
                                      ("NOT_MENTIONED", "E5_UNSUPPORTED"), ("UNCERTAIN", "E2_REPORT_REVIEWED")])
def test_crosslinked_state_evidence_forgery_refuses_with_all_file_hashes_refreshed(bundle, state, tier):
    manifest = copy.deepcopy(bundle["source"])
    root = bundle["candidate"].parent
    data = read_built(root)
    assert verify(data)["provenance_cells"] == 294
    b_rows = data["table"].to_pylist()
    sid = b_rows[0]["sample_id"]
    b_rows[0].update(opacity_core__value=None, opacity_core__state=state, opacity_core__evidence=tier)
    lineage_rows = data["provenance"].to_pylist()
    cell = next(cell for cell in lineage_rows if cell["sample_id"] == sid and cell["feature"] == "opacity_core")
    lineage = json.loads(cell["lineage_json"])
    lineage.update(state=state, evidence_tier=tier, upstream_reader_tier=None)
    cell["lineage_json"] = json.dumps(lineage)
    for name, rows, key in (("train/B_padchest_gr.parquet", b_rows, "table"),
                            ("B_padchest_gr.provenance.parquet", lineage_rows, "provenance")):
        pq.write_table(pa.Table.from_pylist(rows, schema=data[key].schema), root / name)
        manifest["files"][name] = sha256_file(root / name)
    manifest["partition_files"]["train"]["B_padchest_gr.parquet"]["sha256"] = manifest["files"]["train/B_padchest_gr.parquet"]
    source_only_graph(bundle, manifest)
    with pytest.raises(S01InventoryError, match="state/evidence coupling"):
        verify(read_built(root))
    with pytest.raises(ac.ComponentInspectionError, match="S01InventoryError"):
        component_tests.inspect(bundle)
    assert not bundle["out"].exists()


def test_inventory_import_in_a_fresh_process_never_reads_an_ambient_registry(tmp_path):
    script = r"""
import builtins
import io
import sys
from pathlib import Path

reads = []
def guard(function):
    def checked(path, *args, **kwargs):
        if isinstance(path, (str, bytes, Path)) and Path(path).name == "semantic_registry.yaml":
            reads.append(str(path))
            raise AssertionError("ambient registry was opened")
        return function(path, *args, **kwargs)
    return checked
builtins.open = guard(builtins.open)
io.open = guard(io.open)
Path.read_text = guard(Path.read_text)
Path.read_bytes = guard(Path.read_bytes)
sys.path.insert(0, sys.argv[1])
assert "cxr_audit.data.s01_inventory" not in sys.modules
import cxr_audit.data.s01_inventory
assert not reads
assert "cxr_audit.data.padchest_tables" not in sys.modules
assert "cxr_audit.semantics.build_b" not in sys.modules
"""
    source = Path(__file__).resolve().parents[1] / "src"
    completed = subprocess.run([sys.executable, "-I", "-c", script, str(source)], cwd=tmp_path,
                               capture_output=True, text=True, check=False)
    assert completed.returncode == 0, completed.stderr


def test_bound_registry_alias_refuses_before_registry_bytes_or_b_payload_open(bundle, tmp_path, monkeypatch):
    source_only_graph(bundle, bundle["source"])
    ambient = configuration.repo_root()
    isolated = tmp_path / "bound-code-inputs"
    classifier = isolated / "configs/base_model/classifier.yaml"
    classifier.parent.mkdir(parents=True)
    classifier.write_bytes((ambient / "configs/base_model/classifier.yaml").read_bytes())
    registry = isolated / "registry/semantic_registry.yaml"
    registry.parent.mkdir()
    target = registry.with_name("original-registry.yaml")
    before = (ambient / "registry/semantic_registry.yaml").read_bytes()
    target.write_bytes(before)
    registry.symlink_to(target)
    monkeypatch.setattr(configuration, "repo_root", lambda: isolated)
    blocked = {registry, target, bundle["candidate"].parent / "train/B_padchest_gr.parquet",
               bundle["candidate"].parent / "B_padchest_gr.provenance.parquet"}
    with monkeypatch.context() as guarded:
        component_tests.forbid_component_access(guarded, blocked)
        with pytest.raises(ac.ComponentInspectionError):
            component_tests.inspect(bundle)
    assert registry.is_symlink() and target.read_bytes() == before
    assert not bundle["out"].exists()


@pytest.mark.parametrize("name", ["train/Y_padchest_gr.parquet", "train/B_padchest_gr.parquet", "B_padchest_gr.provenance.parquet"])
def test_component_parses_hashed_parquet_bytes_even_during_a_path_swap_and_restore(bundle, monkeypatch, tmp_path, name):
    source_only_graph(bundle, bundle["source"])
    target = bundle["candidate"].parent / name
    original_raw = target.read_bytes()
    original_table = pq.ParquetFile(target).read(use_pandas_metadata=False)
    rows = original_table.to_pylist()
    if name.endswith("Y_padchest_gr.parquet"):
        rows[0]["Y_pcgr_core"] = 0
    elif name.endswith("B_padchest_gr.parquet"):
        rows[0]["patient_id"] = "padchest_gr/swapped-synthetic-patient"
    else:
        rows[1] = copy.deepcopy(rows[0])
    alternate = tmp_path / "alternate-synthetic.parquet"
    pq.write_table(pa.Table.from_pylist(rows, schema=original_table.schema), alternate)
    alternate_raw = alternate.read_bytes()
    assert alternate_raw != original_raw
    capture, parquet = ac._Snapshot.capture, pq.ParquetFile
    state = {"swapped": False, "active": False, "raw": None}
    parsed = []

    def swapped_capture(snapshot, path, **kwargs):
        raw = capture(snapshot, path, **kwargs)
        if path == target and not state["swapped"]:
            state.update(swapped=True, active=True, raw=raw)
            target.write_bytes(alternate_raw)
        return raw

    def swapped_parse(source, *args, **kwargs):
        reader = parquet(source, *args, **kwargs)
        if not state["active"]:
            return reader
        assert target.read_bytes() == alternate_raw

        class ReadThenRestore:
            def read(self, *args, **kwargs):
                try:
                    table = reader.read(*args, **kwargs)
                    parsed.append((isinstance(source, pa.BufferReader), table.equals(original_table, check_metadata=True)))
                    return table
                finally:
                    target.write_bytes(original_raw)
                    state["active"] = False

        return ReadThenRestore()

    monkeypatch.setattr(ac._Snapshot, "capture", swapped_capture)
    monkeypatch.setattr(pq, "ParquetFile", swapped_parse)
    report = component_tests.inspect(bundle)
    assert state["swapped"] and not state["active"] and state["raw"] == original_raw
    assert parsed == [(True, True)]
    assert target.read_bytes() == original_raw
    assert report["analysis_eligible"] is report["real_input_admission"] is False
