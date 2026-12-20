"""Fixed publication/source namespace and complete selected-head relation regressions."""
import copy
import json
import zipfile
from pathlib import Path

import pytest
import test_stream1_head_support as head_tests
import test_stream1_source_join as join_tests

from cxr_audit import cli
from cxr_audit.cloud.copy_source import _Inputs
from cxr_audit.config import repo_root
from cxr_audit.data import pinned_relation, source_join
from cxr_audit.data.padchest_gr import BindingError
from cxr_audit.provenance.hashing import sha256_bytes, sha256_file
from cxr_audit.provenance.stage_start import CodeExecution
from cxr_audit.stageio.contract import load_registry

selected = head_tests.selected


captured = join_tests.captured
release_fixture = join_tests.release_fixture


def rebind(doc, binding):
    from cxr_audit.data import padchest_gr, padchest_tables

    inputs = doc["inputs"]
    binding_path = Path(inputs["binding"]["path"])
    binding_path.write_text(json.dumps(binding))
    target = Path(inputs["manifest"]["path"]).parent
    target = target.with_name(target.name + "_rebound")
    padchest_tables.build_training_tables(padchest_gr.load_release(binding_path, root=binding_path.parent), target)
    for name, path in (("binding", binding_path), ("manifest", target / "B_padchest_gr.manifest.json"),
                       ("config", target / "B_padchest_gr.config.json")):
        inputs[name] = {"path": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size}


@pytest.fixture
def relation_capture(captured):
    capture, out, doc = captured
    binding = json.loads(Path(doc["inputs"]["binding"]["path"]).read_text())
    public_binding = json.loads((repo_root() / "configs/source_bindings/padchest_gr.json").read_text())
    binding["bindings"] = {"negative_category_key": copy.deepcopy(public_binding["bindings"]["negative_category_key"])}
    rebind(doc, binding)
    doc["schema"] = "cxr_audit.synthetic_source_join_capture/2"
    doc["normative"] = {"binding_sha256": pinned_relation.PINS["binding.json"],
                        "registry_sha256": sha256_file(repo_root() / "registry/semantic_registry.yaml"),
                        "amendments_sha256": sha256_file(repo_root() / "protocol/amendments.md")}
    capture.write_text(json.dumps(doc))
    return capture, out, doc


def test_fixed_full_excerpt_and_independent_memberships():
    binding, table, raw = pinned_relation.load_normative(_Inputs())
    assert len(raw) == 44853 and not raw.endswith(b"\n")
    assert len(table) == 24 and sum(map(len, table.values())) == 83
    assert "Negative" not in table and "Normal" not in table
    assert binding["normal_study_rule"]["not_applicable_literal"] == "N/A"


@pytest.mark.parametrize("selected", [[], ["G1"], ["G2"], ["G1", "G2"]])
def test_source_normative_conflict_keeps_both_selected_groups_and_counts(selected):
    heads = [{"id": f"Y_{g}", "kind": "auxiliary", "source_category": g,
              "positive_train_studies": 501 + i} for i, g in enumerate(selected)]
    joined = {"direct_source_pairs": [{"source_category": "G1", "finding_label": "Exact label", "rows": 7}],
              "all_source_pairs": [{"source_category": "G1", "finding_label": "Exact label", "rows": 7}],
              "unassigned_positive_labels": []}
    before = copy.deepcopy((heads, joined))
    diagnostics, reasons, _ = pinned_relation.relate_pairs(joined, {"G1": ["own"], "G2": ["Exact label"]}, heads)
    assert diagnostics == [{"code": "SOURCE_NORMATIVE_GROUP_CONFLICT", "source_group": "G1",
                            "normative_group": "G2", "finding_label": "Exact label", "count": 7}]
    assert list(reasons) == selected and all(reasons.values())
    assert (heads, joined) == before


@pytest.mark.parametrize("label", ["exact label", "Unknown label"])
def test_exact_case_and_outside_vocabulary_stay_unresolved(label):
    heads = [{"id": "Y_G1", "kind": "auxiliary", "source_category": "G1"}]
    pair = {"source_category": "G1", "finding_label": label, "rows": 2}
    diagnostics, reasons, _ = pinned_relation.relate_pairs(
        {"direct_source_pairs": [pair], "all_source_pairs": [pair], "unassigned_positive_labels": []},
        {"G1": ["own"], "G2": ["Exact label"]}, heads)
    assert diagnostics[0]["code"] == "SOURCE_FINDING_OUTSIDE_NORMATIVE_MAP"
    assert reasons["G1"] and not any(d["code"] == "SOURCE_NORMATIVE_GROUP_CONFLICT" for d in diagnostics)


def test_overlaps_unmatched_empty_and_unassigned_are_never_dropped():
    heads = [{"id": "Y_G2", "kind": "auxiliary", "source_category": "G2"}]
    joined = {"direct_source_pairs": [], "all_source_pairs": [
        {"source_category": "", "finding_label": "", "rows": 3},
        {"source_category": "G2", "finding_label": "shared", "rows": 2}],
        "unassigned_positive_labels": [{"finding_label": "shared", "tokens": 4}]}
    diagnostics, reasons, _ = pinned_relation.relate_pairs(joined, {"G1": ["shared"], "G2": ["shared"]}, heads)
    assert {d["code"] for d in reasons["G2"]} == {"FINDING_LABEL_IN_MULTIPLE_CATEGORIES",
        "SOURCE_PAIR_NOT_UNIQUELY_POSITIVE", "UNASSIGNED_POSITIVE_FINDING", "UNATTRIBUTABLE_SOURCE_STATE"}
    assert any(d.get("source_group") == "" and d["count"] == 3 for d in diagnostics)


def test_actual_v2_cli_keeps_heads_unmapped_members_pending_authority_and_privacy(relation_capture, capsys):
    capture, out, doc = relation_capture
    source = json.loads(Path(doc["inputs"]["manifest"]["path"]).read_text())
    assert cli.main(["cohort-build", "--run-id", "synthetic-pinned-relation", "--inspect-source-join", str(capture),
                     "--out", str(out)]) == 0
    report = json.loads(out.read_text())
    inventory = report["head_candidate_inventory"]
    assert report["selected_heads"] == source["head_definitions"]
    assert inventory["head_order"] == source["head_order"]
    assert len(inventory["head_definitions"]) == len(source["head_definitions"])
    for before, after in zip(source["head_definitions"], inventory["head_definitions"], strict=True):
        assert all(after[k] == v for k, v in before.items())
    assert report["normal_study_rule"]["use"] == "study_class_consistency_only"
    assert report["whole_frozen_heads_withheld"] and not report["shared_acceptance_available"]
    assert not any(report[k] for k in ("original_release_authenticated", "release_compatibility_verified",
        "population_completeness_verified", "computational_QC_accepted", "final_acceptance",
        "frozen_head_file_written", "analysis_eligible", "upload_authorized"))
    assert "head_candidate_inventory" not in capsys.readouterr().out
    written = out.read_text()
    studies = json.loads(Path(doc["inputs"]["annotations"]["path"]).read_text())
    for study in studies:
        assert study["StudyID"] not in written and study["ImageID"] not in written
        for finding in study["findings"]:
            assert finding["sentence_en"] not in written
    assert all(ref["path"] not in written for ref in doc["inputs"].values())


@pytest.mark.parametrize("mutation", ["pin", "registry", "amendment", "decoder", "version", "normal", "overwrite"])
def test_v2_refuses_unbound_inputs_before_publication(relation_capture, mutation):
    capture, out, doc = relation_capture
    if mutation == "pin": doc["normative"]["binding_sha256"] = "0" * 64
    elif mutation == "registry": doc["normative"]["registry_sha256"] = "0" * 64
    elif mutation == "amendment": doc["normative"]["amendments_sha256"] = "0" * 64
    elif mutation == "decoder": doc["decoder_sha256"] = "0" * 64
    elif mutation == "version": doc["schema"] = "cxr_audit.synthetic_source_join_capture/3"
    elif mutation == "normal":
        path = Path(doc["inputs"]["binding"]["path"])
        binding = json.loads(path.read_text())
        binding["bindings"]["negative_category_key"]["bound"] = "invented"
        rebind(doc, binding)
    else:
        out.parent.mkdir()
        out.write_bytes(b"preserve")
    capture.write_text(json.dumps(doc))
    with pytest.raises(BindingError, match="Synthetic source join refused"):
        source_join.inspect_source_join(capture=capture, out=out,
            code_execution=CodeExecution("S01", "synthetic-pinned-refusal", "a" * 40))
    assert out.read_bytes() == b"preserve" if mutation == "overwrite" else not out.exists()


@pytest.mark.parametrize("name", ["Table_A1.html", "expected_memberships.json", "binding.json", "ATTRIBUTION.md", "taxonomy_table.py"])
def test_subset_or_reserialized_artifacts_refuse_fixed_pins(monkeypatch, name):
    original = _Inputs.capture

    def changed(self, path, **kwargs):
        if path.name == name:
            kwargs["digest"] = "0" * 64
        return original(self, path, **kwargs)

    monkeypatch.setattr(_Inputs, "capture", changed)
    with pytest.raises(PermissionError):
        pinned_relation.load_normative(_Inputs())


def test_selected_category_missing_from_normative_table_is_retained_unresolved(selected):
    _, table, raw = pinned_relation.load_normative(_Inputs())
    source_raw = json.dumps(selected["manifest"]).encode()
    relationship = {"schema": "cxr_audit.s01_category_finding_relationship/1",
                    "source_s01_manifest_sha256": sha256_bytes(source_raw),
                    "taxonomy_source_sha256": pinned_relation.PINS["Table_A1.html"],
                    "taxonomy_release": "arXiv:2411.05085v1", "taxonomy_version": "Table A.1",
                    "category_finding_labels": table}
    result = pinned_relation.build_head_candidate_inventory(
        manifest_raw=source_raw, records=selected["records"], labels=selected["labels"],
        expected_policy=selected["policy"], registry=load_registry(),
        relationship_raw=json.dumps(relationship).encode(), taxonomy_raw=raw)
    head = result["head_definitions"][1]
    assert head["source_category"] == "Consolidation"
    assert head["source_finding_labels"] is None and head["category_mapping"] is None
    assert any(d["code"] == "MISSING_EXACT_CATEGORY_RELATIONSHIP" for d in result["diagnostics"])
    assert head["positive_train_studies"] == 1
    assert not result["frozen_head_file_written"]


def test_full_unobserved_normative_members_and_unmapped_labels_preserved(release_fixture, tmp_path, monkeypatch):
    from test_stream1_head_support import load_built
    from test_stream1_padchest_adapter import csv_text, receipt

    from cxr_audit.data import padchest_gr, padchest_tables
    from cxr_audit.data.head_candidates import build_head_candidate_inventory
    from cxr_audit.provenance.hashing import sha256_bytes
    from cxr_audit.stageio.contract import load_registry
    from cxr_audit.stageio.fitting import category_mapping

    root, binding_path, binding = release_fixture
    path = root / "master.zip"
    rows = padchest_gr._csv(path, "master.csv")
    for row in rows:
        if row["label_group"] == "Consolidation":
            row["label_group"] = "Nodule"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("master.csv", csv_text(rows))
    binding["runtime"]["sources"]["patient_mapping"] = receipt(path, root)
    binding_path.write_text(json.dumps(binding))
    policy = {"min_positive_train_studies": 1}
    monkeypatch.setattr(padchest_tables, "load_yaml", lambda _: {"heads": dict(policy)})
    target = tmp_path / "selected"
    padchest_tables.build_training_tables(padchest_gr.load_release(binding_path, root=root), target)
    data = load_built(target, policy)
    _, table, raw = pinned_relation.load_normative(_Inputs())
    manifest_raw = json.dumps(data["manifest"]).encode()
    relation = {"schema": "cxr_audit.s01_category_finding_relationship/2",
                "source_s01_manifest_sha256": sha256_bytes(manifest_raw),
                "taxonomy_source_sha256": sha256_bytes(raw), "taxonomy_release": "arXiv:2411.05085",
                "taxonomy_version": "v1 Table A.1", "taxonomy_format": pinned_relation.FORMAT,
                "category_finding_labels": {"Negative": ["N/A"], **table}}
    registry = load_registry()
    inventory = build_head_candidate_inventory(manifest_raw=manifest_raw, records=data["records"],
        labels=data["labels"], expected_policy=policy, registry=registry,
        relationship_raw=json.dumps(relation).encode(), taxonomy_raw=raw)
    head = inventory["head_definitions"][1]
    assert head["source_category"] == "Nodule" and head["positive_train_studies"] == 1
    assert head["source_finding_labels"] == table["Nodule"] and len(head["source_finding_labels"]) == 12
    assert head["category_mapping"] == category_mapping(registry, table["Nodule"])
    assert head["category_mapping"]["unmapped_labels"]
    assert inventory["head_order"] == data["manifest"]["head_order"]
    assert not inventory["frozen_head_file_written"]


def test_actual_source_mutation_after_composition_refuses_publication(relation_capture, monkeypatch):
    capture, out, doc = relation_capture
    original = pinned_relation.extend_relation

    def changed(**kwargs):
        result = original(**kwargs)
        path = Path(doc["inputs"]["annotations"]["path"])
        path.write_bytes(path.read_bytes() + b" ")
        return result

    monkeypatch.setattr(pinned_relation, "extend_relation", changed)
    with pytest.raises(BindingError, match="Synthetic source join refused"):
        source_join.inspect_source_join(capture=capture, out=out,
            code_execution=CodeExecution("S01", "synthetic-mutation", "a" * 40))
    assert not out.exists()


@pytest.mark.parametrize("kind", ["unassigned", "empty_group", "empty_tokens", "invalid_tokens"])
def test_unattributable_states_block_every_selected_category(kind):
    joined = {"direct_source_pairs": [], "all_source_pairs": [], "unassigned_positive_labels": [], "diagnostics": []}
    if kind == "unassigned":
        joined["unassigned_positive_labels"] = [{"finding_label": "Unknown", "tokens": 3}]
    elif kind == "empty_group":
        joined["all_source_pairs"] = [{"source_category": "", "finding_label": "Unknown", "rows": 3}]
    else:
        code = "POSITIVE_FINDING_WITHOUT_TOKEN" if kind == "empty_tokens" else "INVALID_POSITIVE_TOKEN_LIST"
        joined["diagnostics"] = [{"code": code, "count": 3}]
    heads = [{"id": f"Y_{g}", "kind": "auxiliary", "source_category": g} for g in ("G1", "G2")]
    _, reasons, unknown = pinned_relation.relate_pairs(joined, {"G1": ["known"], "G2": ["other"]}, heads)
    assert unknown and unknown[0]["count"] == 3
    assert all({"code": "UNATTRIBUTABLE_SOURCE_STATE"} in reason for reason in reasons.values())


@pytest.mark.parametrize("field,value", [("bound", "wrong"), ("tier", "wrong")])
def test_hash_consistent_wrong_normal_rule_reaches_specific_guard(relation_capture, field, value):
    capture, out, doc = relation_capture
    binding = json.loads(Path(doc["inputs"]["binding"]["path"]).read_text())
    binding["bindings"]["negative_category_key"][field] = value
    rebind(doc, binding)
    capture.write_text(json.dumps(doc))
    with pytest.raises(BindingError, match="Pinned taxonomy relation has inconsistent captured inputs"):
        source_join._inspect(capture, out, CodeExecution("S01", "synthetic-wrong-rule", "a" * 40))
    assert not out.exists()



def test_explicit_nonselected_group_is_attributable_even_with_unknown_label():
    pair = {"source_category": "Other", "finding_label": "Unknown", "rows": 3}
    _, reasons, unknown = pinned_relation.relate_pairs(
        {"direct_source_pairs": [], "all_source_pairs": [pair], "unassigned_positive_labels": []},
        {"G1": ["known"]}, [{"id": "Y_G1", "kind": "auxiliary", "source_category": "G1"}])
    assert unknown == [] and reasons == {"G1": []}


def test_composed_report_propagates_global_unresolved_to_core(relation_capture, monkeypatch):
    capture, out, _ = relation_capture
    original = source_join.compare_source_rows

    def synthetic_unattributable_state(*args):
        joined = original(*args)
        joined["diagnostics"].append({"code": "INVALID_POSITIVE_TOKEN_LIST", "count": 1})
        return joined

    # Inject one component diagnostic to exercise report propagation, independent
    # of the original-release/source decoder authority that remains unavailable.
    monkeypatch.setattr(source_join, "compare_source_rows", synthetic_unattributable_state)
    source_join.inspect_source_join(capture=capture, out=out,
        code_execution=CodeExecution("S01", "synthetic-core-propagation", "a" * 40))
    report = json.loads(out.read_text())
    heads = report["head_candidate_inventory"]["head_definitions"]
    assert heads[0]["kind"] == "core"
    assert all(h["mapping_status"] == "UNRESOLVED" for h in heads)
    assert all({"code": "UNATTRIBUTABLE_SOURCE_STATE"} in h["unresolved_reasons"] for h in heads)
    assert report["unresolved_selected_heads"] == report["head_candidate_inventory"]["head_order"]
    assert report["whole_frozen_heads_withheld"] and not report["frozen_head_file_written"]
