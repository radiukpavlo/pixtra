"""Source-bound head support from actual synthetic S01 producers; no final publication."""
import copy
import csv
import io
import json
import zipfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import test_stream1_acceptance_components as component_tests
from PIL import Image
from test_stream1_padchest_adapter import release_fixture as source_release

from cxr_audit.data import padchest_canvas, padchest_tables
from cxr_audit.data.head_support import HeadSupportError, verify_training_head_support
from cxr_audit.data.padchest_gr import load_release
from cxr_audit.provenance import acceptance_components as ac
from cxr_audit.provenance.hashing import sha256_file, sha256_json

release_fixture = source_release
bundle = component_tests.bundle


def load_built(root, policy):
    manifest = json.loads((root / "B_padchest_gr.manifest.json").read_text())
    records = [json.loads(line) for line in (root / "normalized_padchest_gr_train.jsonl").read_text().splitlines()]
    labels = pq.read_table(root / "train/Y_padchest_gr.parquet")
    return {"manifest": manifest, "records": records, "labels": labels, "policy": policy}


def verify(data):
    return verify_training_head_support(data["manifest"], data["records"], data["labels"], expected_policy=data["policy"])


def table_rows(data, mutate):
    rows = data["labels"].to_pylist()
    mutate(rows)
    data["labels"] = pa.Table.from_pylist(rows, schema=data["labels"].schema)


@pytest.fixture
def selected(release_fixture, tmp_path, monkeypatch):
    root, binding, _ = release_fixture
    policy = {"min_positive_train_studies": 1}
    monkeypatch.setattr(padchest_tables, "load_yaml", lambda _: {"heads": dict(policy)})
    target = tmp_path / "selected"
    padchest_tables.build_training_tables(load_release(binding, root=root), target)
    return load_built(target, policy)


@pytest.mark.parametrize("threshold,selected_heads", [(1, 1), (2, 0), (100, 0)])
def test_actual_producer_support_boundary_and_normal_exclusion(release_fixture, tmp_path, monkeypatch, threshold, selected_heads):
    root, binding, _ = release_fixture
    policy = {"min_positive_train_studies": threshold}
    monkeypatch.setattr(padchest_tables, "load_yaml", lambda _: {"heads": dict(policy)})
    target = tmp_path / "selected"
    manifest = padchest_tables.build_training_tables(load_release(binding, root=root), target)
    before = (target / "B_padchest_gr.manifest.json").read_bytes()
    result = verify(load_built(target, policy))
    assert result == {"source_studies": 3, "selected_auxiliary_heads": selected_heads, "core_observed_positive_studies": 1}
    assert "Y_aux_normal" not in manifest["head_order"]
    assert manifest["heads_status"] == "CANDIDATE_NOT_FROZEN"
    assert "positive_train_studies" not in manifest["head_definitions"][0]
    assert (target / "B_padchest_gr.manifest.json").read_bytes() == before


def test_actual_producer_uses_count_then_exact_category_order(release_fixture, tmp_path, monkeypatch):
    root, binding_path, binding = release_fixture
    source = root / "master.zip"
    with zipfile.ZipFile(source) as archive:
        rows = list(csv.DictReader(io.StringIO(archive.read("master.csv").decode())))
    rows[1]["label_group"], rows[2]["label_group"] = "AAA Source", "ZZZ Source"
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr("master.csv", buffer.getvalue())
    binding["runtime"]["sources"]["patient_mapping"].update(bytes=source.stat().st_size, sha256=sha256_file(source))
    component_tests.save(binding_path, binding)
    policy = {"min_positive_train_studies": 1}
    monkeypatch.setattr(padchest_tables, "load_yaml", lambda _: {"heads": dict(policy)})
    target = tmp_path / "selected"
    padchest_tables.build_training_tables(load_release(binding_path, root=root), target)
    data = load_built(target, policy)
    assert verify(data)["selected_auxiliary_heads"] == 3
    assert [d["source_category"] for d in data["manifest"]["head_definitions"]][1:] == ["AAA Source", "Consolidation", "ZZZ Source"]
    data["manifest"]["head_order"][1:3] = list(reversed(data["manifest"]["head_order"][1:3]))
    with pytest.raises(HeadSupportError, match="selection, ordered definitions"):
        verify(data)


def test_technical_qc_does_not_reduce_original_source_support(selected):
    selected["records"][0]["meta"]["qc_finite"] = False
    def block(rows):
        rows[0].update(Y_pcgr_core=None, Y_pcgr_core__state="QC_BLOCKED",
                       Y_aux_consolidation=None, Y_aux_consolidation__state="QC_BLOCKED")
    table_rows(selected, block)
    selected["manifest"]["core_label_counts"] = {"None": 1, "0": 2}
    assert verify(selected)["selected_auxiliary_heads"] == 1
    assert selected["manifest"]["auxiliary_head_counts"] == {"Y_aux_consolidation": 1}
    selected["manifest"]["auxiliary_head_counts"]["Y_aux_consolidation"] = 0
    with pytest.raises(HeadSupportError, match="support differ"):
        verify(selected)


@pytest.mark.parametrize("mutation", ["study", "sample", "groups", "normal_mix", "category_case", "slug_collision"])
def test_duplicate_or_changed_source_taxonomy_cannot_inflate_or_relabel_support(selected, mutation):
    if mutation == "study":
        selected["records"][1]["meta"]["study_id"] = selected["records"][0]["meta"]["study_id"]
    elif mutation == "sample":
        selected["records"][1]["meta"]["sample_id"] = selected["records"][0]["meta"]["sample_id"]
    elif mutation == "groups":
        selected["records"][0]["source_label_groups"] *= 2
    elif mutation == "normal_mix":
        selected["records"][0]["source_label_groups"] = ["Consolidation", "Normal"]
    elif mutation == "category_case":
        selected["records"][0]["source_label_groups"] = ["consolidation"]
    else:
        selected["records"][0]["source_label_groups"] = ["A B", "A-B"]
    with pytest.raises(HeadSupportError):
        verify(selected)


@pytest.mark.parametrize("mutation", ["swapped_auxiliary", "unobserved_nonnull", "observed_null", "unexpected_qc", "core_counts", "bool_support", "inline_exclusions"])
def test_bound_y_membership_states_and_typed_support_are_verified(selected, mutation):
    if mutation == "swapped_auxiliary":
        def swap(rows):
            rows[0]["Y_aux_consolidation"], rows[1]["Y_aux_consolidation"] = 0, 1
        table_rows(selected, swap)
    elif mutation == "unobserved_nonnull":
        table_rows(selected, lambda rows: rows[0].update(Y_pcgr_core__state="UNCERTAIN"))
    elif mutation == "observed_null":
        table_rows(selected, lambda rows: rows[0].update(Y_pcgr_core=None))
    elif mutation == "unexpected_qc":
        table_rows(selected, lambda rows: rows[0].update(Y_aux_consolidation=None, Y_aux_consolidation__state="QC_BLOCKED"))
    elif mutation == "core_counts":
        selected["manifest"]["core_label_counts"] = {"1": 2, "0": 1}
    elif mutation == "bool_support":
        selected["manifest"]["head_definitions"][1]["positive_train_studies"] = True
        selected["manifest"]["auxiliary_head_counts"]["Y_aux_consolidation"] = True
    else:
        selected["manifest"]["head_definitions"][0]["antecedent_exclusions"] = {"assertions": [], "location_features": []}
    with pytest.raises(HeadSupportError):
        verify(selected)


@pytest.mark.parametrize("value", [True, 1.0, 0, -1])
def test_policy_threshold_is_a_positive_integer_without_coercion(selected, value):
    selected["policy"] = {"min_positive_train_studies": value}
    selected["manifest"]["head_selection_policy"] = dict(selected["policy"])
    selected["manifest"]["head_selection_policy_sha256"] = sha256_json(selected["policy"])
    with pytest.raises(HeadSupportError, match="positive integer"):
        verify(selected)


def source_only_graph(bundle, manifest):
    component_tests.save(bundle["candidate"], manifest)
    node = component_tests.component(bundle, "s01_candidate")
    node.update(sha256=sha256_file(bundle["candidate"]), bytes=bundle["candidate"].stat().st_size)
    bundle["graph"]["artifacts"] = [node]
    bundle["graph"]["source_s01_manifest_sha256"] = node["sha256"]
    component_tests.save(bundle["graph_path"], bundle["graph"])


@pytest.mark.parametrize("mutation", ["core_counts", "duplicate_study", "subthreshold_head", "wrong_arrow_type", "typed_support_count"])
def test_hash_consistent_s01_component_forgery_is_recomputed_from_bound_sources(bundle, mutation):
    manifest = copy.deepcopy(bundle["source"])
    source = bundle["candidate"].parent
    if mutation == "core_counts":
        manifest["core_label_counts"] = {"1": 2, "0": 1}
    elif mutation == "duplicate_study":
        normalized = source / "normalized_padchest_gr_train.jsonl"
        records = [json.loads(line) for line in normalized.read_text().splitlines()]
        records[1]["meta"]["study_id"] = records[0]["meta"]["study_id"]
        normalized.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
        manifest["files"][normalized.name] = sha256_file(normalized)
    elif mutation == "subthreshold_head":
        # Full self-consistent label columns/manifest claim support 100, while
        # the bound source ledger contains only one positive source study.
        manifest["head_order"].append("Y_aux_consolidation")
        manifest["head_definitions"].append({"id": "Y_aux_consolidation", "kind": "auxiliary",
                                               "source_category": "Consolidation", "positive_train_studies": 100})
        manifest["auxiliary_head_counts"] = {"Y_aux_consolidation": 100}
        path = source / "train/Y_padchest_gr.parquet"
        table = pq.read_table(path).append_column("Y_aux_consolidation", pa.array([1, 0, 0], type=pa.int8()))
        table = table.append_column("Y_aux_consolidation__state", pa.array(["OBSERVED"] * 3))
        pq.write_table(table, path)
        digest = sha256_file(path)
        manifest["files"]["train/" + path.name] = digest
        manifest["partition_files"]["train"][path.name]["sha256"] = digest
    elif mutation == "wrong_arrow_type":
        path = source / "train/Y_padchest_gr.parquet"
        table = pq.read_table(path)
        column = table.schema.get_field_index("Y_pcgr_core")
        table = table.set_column(column, "Y_pcgr_core", table["Y_pcgr_core"].cast(pa.float64()))
        pq.write_table(table, path)
        digest = sha256_file(path)
        manifest["files"]["train/" + path.name] = digest
        manifest["partition_files"]["train"][path.name]["sha256"] = digest
    else:
        manifest["core_label_counts"]["1"] = True
    source_only_graph(bundle, manifest)
    assert sha256_file(bundle["candidate"]) == bundle["graph"]["source_s01_manifest_sha256"]
    with pytest.raises(ac.ComponentInspectionError, match="HeadSupportError"):
        component_tests.inspect(bundle)
    assert not bundle["out"].exists()


def test_s01_component_policy_hash_mismatch_refuses_before_y_parquet_open(bundle, monkeypatch):
    manifest = copy.deepcopy(bundle["source"])
    manifest["head_selection_policy_sha256"] = "b" * 64
    source_only_graph(bundle, manifest)
    monkeypatch.setattr(pq, "ParquetFile", lambda *a, **kw: pytest.fail("Y opened after policy refusal"))
    with pytest.raises(ac.ComponentInspectionError, match="head policy differs"):
        component_tests.inspect(bundle)
    assert not bundle["out"].exists()


def test_s01_component_consumed_classifier_hash_cannot_bless_another_policy(bundle, monkeypatch):
    manifest = copy.deepcopy(bundle["source"])
    manifest["publication_identity"]["configuration_sources"]["configs/base_model/classifier.yaml"] = "b" * 64
    source_only_graph(bundle, manifest)
    monkeypatch.setattr(pq, "ParquetFile", lambda *a, **kw: pytest.fail("Y opened before classifier hash matched"))
    with pytest.raises(ac.ComponentInspectionError, match="pinned hash"):
        component_tests.inspect(bundle)
    assert not bundle["out"].exists()



def test_actual_s02_exclusion_does_not_reselect_s01_supported_heads(release_fixture, tmp_path, monkeypatch):
    root, binding_path, binding = release_fixture
    # Nonconstant source image passes S01 technical QC, but its single nonzero
    # pixel leaves a zero 0.5/99.5-percentile span and is excluded by actual S02.
    pixels = np.zeros((20, 20), dtype=np.uint16)
    pixels[-1, -1] = 4095
    image = root / "synthetic0.png"
    Image.fromarray(pixels).save(image)
    image_manifest = root / "images.json"
    images = json.loads(image_manifest.read_text())
    images[0].update(width=20, height=20)
    images[0]["source"].update(bytes=image.stat().st_size, sha256=sha256_file(image))
    component_tests.save(image_manifest, images)
    binding["runtime"]["image_manifest"].update(bytes=image_manifest.stat().st_size, sha256=sha256_file(image_manifest))
    component_tests.save(binding_path, binding)
    policy = {"min_positive_train_studies": 1}
    monkeypatch.setattr(padchest_tables, "load_yaml", lambda _: {"heads": dict(policy)})
    target = tmp_path / "s01"
    source = padchest_tables.build_training_tables(load_release(binding_path, root=root), target)
    cache = padchest_canvas.build_padchest_cache(source_manifest=target / "B_padchest_gr.manifest.json",
                                                data_root=root, out=tmp_path / "s02", shard_size=2)
    assert source["included"] == 3 and cache["included"] == 2 and cache["excluded"] == 1
    assert verify(load_built(target, policy)) == {"source_studies": 3, "selected_auxiliary_heads": 1,
                                                 "core_observed_positive_studies": 1}
    assert source["auxiliary_head_counts"] == {"Y_aux_consolidation": 1}
