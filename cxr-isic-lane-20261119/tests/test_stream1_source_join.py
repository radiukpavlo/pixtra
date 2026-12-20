"""Captured synthetic source joins conserve rows without fabricating release authority."""
import copy
import json
import zipfile
from pathlib import Path

import pytest
from test_stream1_padchest_adapter import csv_text, receipt
from test_stream1_padchest_adapter import release_fixture as source_release

from cxr_audit import cli
from cxr_audit.data import padchest_gr, padchest_tables, source_join
from cxr_audit.provenance import stage_start
from cxr_audit.provenance.hashing import sha256_file
from cxr_audit.provenance.stage_start import CodeExecution

release_fixture = source_release


def rows():
    study = {"StudyID": "synthetic-id", "ImageID": "synthetic-image", "findings": [
        {"abnormal": True, "sentence_en": "PRIVATE_SYNTHETIC_SENTINEL", "labels": ["NA", "N/A"]}]}
    master = [{"StudyID": study["StudyID"], "ImageID": study["ImageID"],
               "sentence_en": "PRIVATE_SYNTHETIC_SENTINEL", "label": label, "label_group": "Synthetic group"}
              for label in ("NA", "N/A")]
    return [study], master


def test_exact_positive_tokens_conserved_without_admission_or_private_keys():
    studies, master = rows()
    result = source_join.compare_source_rows(studies, master, [])
    assert result["counts"]["positive_tokens_matched"] == 2
    assert result["row_classes"] == {"positive": 2, "negative_sentence": 0, "unresolved": 0}
    assert {p["finding_label"] for p in result["direct_source_pairs"]} == {"NA", "N/A"}
    assert "PRIVATE_SYNTHETIC_SENTINEL" not in json.dumps(result)
    assert "ADMITTED_ORIGINAL_POPULATION_INVENTORY" in result["remaining_requirements"]


@pytest.mark.parametrize("mutation,code", [
    ("empty", "POSITIVE_FINDING_WITHOUT_TOKEN"),
    ("duplicate_json", "AMBIGUOUS_JSON_FINDING_TOKEN"),
    ("duplicate_master", "DUPLICATE_MASTER_TOKEN_JOIN"),
    ("conflicting_group", "CONFLICTING_MASTER_CATEGORY"),
    ("missing_group", "POSITIVE_MASTER_GROUP_MISSING"),
    ("missing_master", "JSON_POSITIVE_TOKEN_WITHOUT_MASTER_ROW"),
    ("extra_master", "UNMATCHED_MASTER_ROW"),
    ("normal", "NORMAL_PURITY_VIOLATION"),
    ("case", "JSON_POSITIVE_TOKEN_WITHOUT_MASTER_ROW"),
    ("duplicate_token", "DUPLICATE_JSON_FINDING_TOKEN"),
    ("invalid_token", "INVALID_POSITIVE_TOKEN_LIST"),
    ("unknown_group", "STUDY_CATEGORY_UNRESOLVED"),
    ("orphan_master", "MASTER_STUDY_NOT_IN_JSON"),
    ("negative_only", "NON_NORMAL_GROUP_WITHOUT_POSITIVE_FINDING"),
])
def test_unresolved_states_cannot_disappear_from_population(mutation, code):
    studies, master = rows()
    if mutation == "empty": studies[0]["findings"][0]["labels"] = []
    elif mutation == "duplicate_json": studies[0]["findings"] *= 2
    elif mutation == "duplicate_master": master.append(copy.deepcopy(master[0]))
    elif mutation == "conflicting_group": master.append({**master[0], "label_group": "Other group"})
    elif mutation == "missing_group": master[0]["label_group"] = ""
    elif mutation == "missing_master": master.pop()
    elif mutation == "extra_master": master.append({**master[0], "label": "unmatched"})
    elif mutation == "normal":
        for row in master: row["label_group"] = "Normal"
    elif mutation == "duplicate_token": studies[0]["findings"][0]["labels"].append("NA")
    elif mutation == "invalid_token": studies[0]["findings"][0]["labels"] = [None]
    elif mutation == "unknown_group":
        for row in master: row["label_group"] = ""
    elif mutation == "orphan_master": master[0]["StudyID"] = "synthetic-orphan"
    elif mutation == "negative_only": studies[0]["findings"][0]["abnormal"] = False
    else: master[0]["label"] = "na"
    result = source_join.compare_source_rows(studies, master, [])
    assert code in {d["code"] for d in result["diagnostics"]}
    assert sum(result["row_classes"].values()) == len(master)
    assert sum(p["rows"] for p in result["all_source_pairs"]) == len(master)
    if mutation == "missing_master":
        assert result["unassigned_positive_labels"] == [{"finding_label": "N/A", "tokens": 1}]
    if mutation == "negative_only":
        assert result["study_classes"] == {"normal": 0, "non_normal": 0, "unresolved": 1}
        assert result["row_classes"] == {"positive": 0, "negative_sentence": 0, "unresolved": 2}
    assert result["counts"]["findings"] == len(studies[0]["findings"])
    assert result["counts"].get("positive_tokens_matched", 0) + result["counts"].get("positive_tokens_unresolved", 0) \
        == result["counts"]["positive_tokens"]


@pytest.fixture
def captured(release_fixture, tmp_path, monkeypatch):
    root, _, binding = release_fixture
    studies = json.loads((root / "reports.json").read_text())
    master_path = root / "master.zip"
    master = padchest_gr._csv(master_path, "master.csv")
    for row, study in zip(master, studies, strict=True):
        row["sentence_en"] = study["findings"][0]["sentence_en"]
        row["label"] = "consolidation" if study["findings"][0]["abnormal"] else ""
    with zipfile.ZipFile(master_path, "w") as archive:
        archive.writestr("master.csv", csv_text(master))
    binding["runtime"]["sources"]["patient_mapping"] = receipt(master_path, root)
    binding_path = root / "binding.json"
    binding_path.write_text(json.dumps(binding))
    candidate = tmp_path / "candidate"
    padchest_tables.build_training_tables(padchest_gr.load_release(binding_path, root=root), candidate)
    monkeypatch.setattr(stage_start, "git_state", lambda *a, **kw: {"commit": "a" * 40, "dirty": False})
    paths = {"manifest": candidate / "B_padchest_gr.manifest.json",
             "config": candidate / "B_padchest_gr.config.json", "binding": binding_path,
             "annotations": root / "reports.json", "master": master_path, "split_index": root / "split_index.csv"}
    doc = {"schema": "cxr_audit.synthetic_source_join_capture/1", "scope": "synthetic_train_only",
           "join": copy.deepcopy(source_join.JOIN), "decoder_sha256": sha256_file(padchest_gr.__file__),
           "inputs": {k: {"path": str(p), "sha256": sha256_file(p), "bytes": p.stat().st_size}
                      for k, p in paths.items()}}
    capture = tmp_path / "capture.json"
    capture.write_text(json.dumps(doc))
    return capture, tmp_path / "output" / "join.json", doc


def test_actual_single_cli_reads_bound_sources_and_keeps_pending_negative_rule(captured, capsys):
    capture, out, doc = captured
    assert cli.main(["cohort-build", "--run-id", "synthetic-source-join", "--inspect-source-join", str(capture),
                     "--out", str(out)]) == 0
    report = json.loads(out.read_text())
    assert report["counts"]["positive_tokens_matched"] == 1
    assert report["row_classes"] == {"positive": 1, "negative_sentence": 0, "unresolved": 2}
    assert report["study_classes"] == {"normal": 2, "non_normal": 1, "unresolved": 0}
    assert report["selected_heads"] and report["selected_heads"][0]["id"] == "Y_pcgr_core"
    assert not any(report[k] for k in ("original_release_authenticated", "release_compatibility_verified",
                                       "population_completeness_verified", "frozen_head_file_written",
                                       "analysis_eligible", "upload_authorized"))
    assert "Synthetic unmatched negative" not in capsys.readouterr().out
    written = out.read_text()
    for ref in doc["inputs"].values():
        assert ref["path"] not in written
    annotations = json.loads(Path(doc["inputs"]["annotations"]["path"]).read_text(encoding="utf-8"))
    for study in annotations:
        assert study["StudyID"] not in written and study["ImageID"] not in written
        for finding in study["findings"]:
            assert finding["sentence_en"] not in written


@pytest.mark.parametrize("mutation", ["scope", "decoder", "master_hash", "config_hash", "overwrite"])
def test_captured_refusals_never_publish_or_expose_source(captured, mutation):
    capture, out, doc = captured
    if mutation == "scope": doc["scope"] = "test"
    elif mutation == "decoder": doc["decoder_sha256"] = "0" * 64
    elif mutation == "master_hash": doc["inputs"]["master"]["sha256"] = "0" * 64
    elif mutation == "config_hash": doc["inputs"]["config"]["sha256"] = "0" * 64
    else:
        out.parent.mkdir()
        out.write_bytes(b"preserved")
    capture.write_text(json.dumps(doc))
    with pytest.raises(padchest_gr.BindingError) as exc:
        source_join.inspect_source_join(capture=capture, out=out,
                                       code_execution=CodeExecution("S01", "synthetic-join", "a" * 40))
    assert "PRIVATE_SYNTHETIC_SENTINEL" not in str(exc.value)
    assert out.read_bytes() == b"preserved" if mutation == "overwrite" else not out.exists()


@pytest.mark.parametrize("zipped", [False, True])
def test_decoder_retains_literal_na_empty_bom_and_multiline(tmp_path, zipped):
    payload = '\ufefflabel,sentence_en\r\nNA,"Synthetic line one\nline two"\r\nN/A,Synthetic.\r\n,Synthetic empty.\r\n'.encode()
    path = tmp_path / ("source.zip" if zipped else "source.csv")
    if zipped:
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("master.csv", payload)
    else:
        path.write_bytes(payload)
    decoded = padchest_gr._csv(path, "master.csv" if zipped else None)
    assert [row["label"] for row in decoded] == ["NA", "N/A", ""]
    assert decoded[0]["sentence_en"] == "Synthetic line one\nline two"


def test_decoder_refuses_duplicate_named_zip_member(tmp_path):
    path = tmp_path / "duplicate.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("master.csv", b"label\nNA\n")
        with pytest.warns(UserWarning, match="Duplicate name"):
            archive.writestr("master.csv", b"label\nN/A\n")
    with pytest.raises(padchest_gr.BindingError, match="absent or duplicated"):
        padchest_gr._csv(path, "master.csv")


def test_source_join_mixed_cli_modes_refuse_before_capture_io(tmp_path, monkeypatch):
    monkeypatch.setattr(source_join, "_path", lambda *a: pytest.fail("capture opened before mode guard"))
    out = tmp_path / "new.json"
    assert cli.main(["cohort-build", "--run-id", "synthetic-mixed", "--inspect-source-join",
                     str(tmp_path / "missing.json"), "--schema-only", "--out", str(out)]) != 0
    assert not out.exists()
