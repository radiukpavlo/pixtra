"""Captured synthetic F1/F2 joins; pending source authority never becomes admission."""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

from cxr_audit.cloud.copy_source import _Inputs, _path
from cxr_audit.data.padchest_gr import SPLIT_INDEX_COLUMNS, BindingError, _csv
from cxr_audit.provenance import acceptance_components as ac
from cxr_audit.provenance.hashing import is_sha256
from cxr_audit.provenance.stage_start import CodeExecution

JOIN = {"schema": "cxr_audit.source_finding_join/1", "mode": "positive_token_exact",
        "key_fields": ["StudyID", "ImageID", "sentence_en", "label"],
        "string_comparison": "exact_unicode_codepoints", "whitespace_normalization": "none",
        "case_mapping": "none", "positive_cardinality": "one_master_row_per_json_positive_token",
        "unmatched_policy": "typed_unresolved_no_admission",
        "master_decoder": "src/cxr_audit/data/padchest_gr.py:_csv",
        "negative_sentence_binding": "PENDING_SOURCE_CONTRACT"}


def _require(ok):
    if not ok:
        raise BindingError("Synthetic source join has incomplete or inconsistent captured inputs")


def compare_source_rows(studies, master, selected_heads):
    """Conserve all supplied rows/findings/tokens, retaining ambiguous pairings.

    This deliberately does not claim an admitted original population inventory.
    Normal purity is a consistency diagnostic, never permission to infer negatives.
    No sentence, study/image id or source pointer enters the returned inventory.
    """
    _require(isinstance(studies, list) and studies and isinstance(master, list) and master)
    diagnostics = Counter()
    tokens = defaultdict(list)
    study_info = {}
    counts = Counter({"studies": len(studies), "master_rows": len(master), "findings": 0,
                      "positive_findings": 0, "positive_tokens": 0, "negative_findings": 0})
    for study in studies:
        _require(isinstance(study, dict) and all(isinstance(study.get(k), str) and study[k]
                                              for k in ("StudyID", "ImageID")))
        key = (study["StudyID"], study["ImageID"])
        _require(key not in study_info and isinstance(study.get("findings"), list))
        info = {"positive": False, "groups": set()}
        study_info[key] = info
        for index, finding in enumerate(study["findings"]):
            counts["findings"] += 1
            _require(isinstance(finding, dict) and type(finding.get("abnormal")) is bool
                     and isinstance(finding.get("sentence_en"), str) and finding["sentence_en"])
            if not finding["abnormal"]:
                counts["negative_findings"] += 1
                continue
            info["positive"] = True
            counts["positive_findings"] += 1
            labels = finding.get("labels")
            if not isinstance(labels, list) or any(not isinstance(x, str) or not x for x in labels):
                diagnostics["INVALID_POSITIVE_TOKEN_LIST"] += 1
                continue
            if not labels:
                diagnostics["POSITIVE_FINDING_WITHOUT_TOKEN"] += 1
            counts["positive_tokens"] += len(labels)
            if len(labels) != len(set(labels)):
                diagnostics["DUPLICATE_JSON_FINDING_TOKEN"] += 1
            for label in labels:
                tokens[(*key, finding["sentence_en"], label)].append(index)
    master_keys = defaultdict(list)
    for row in master:
        _require(isinstance(row, dict) and all(k in row and isinstance(row[k], str)
                 for k in ("StudyID", "ImageID", "sentence_en", "label", "label_group")))
        key = tuple(row[k] for k in ("StudyID", "ImageID", "sentence_en", "label"))
        master_keys[key].append(row["label_group"])
        if key[:2] in study_info:
            study_info[key[:2]]["groups"].add(row["label_group"])
        else:
            diagnostics["MASTER_STUDY_NOT_IN_JSON"] += 1
    pairs = Counter()
    all_pairs = Counter((row["label_group"], row["label"]) for row in master)
    unassigned = Counter()
    row_classes = Counter({"positive": 0, "negative_sentence": 0, "unresolved": 0})
    for key, groups in master_keys.items():
        if len(groups) > 1:
            diagnostics["DUPLICATE_MASTER_TOKEN_JOIN"] += len(groups)
        if len(set(groups)) > 1:
            diagnostics["CONFLICTING_MASTER_CATEGORY"] += len(groups)
        targets = tokens.get(key, [])
        matched = len(targets) == len(groups) == 1 and all(key) and bool(groups[0])
        if matched:
            row_classes["positive"] += 1
            pairs[(groups[0], key[3])] += 1
        else:
            row_classes["unresolved"] += len(groups)
            if not targets:
                diagnostics["UNMATCHED_MASTER_ROW"] += len(groups)
                diagnostics["NEGATIVE_ROW_CLASS_CONTRACT_MISSING"] += len(groups)
            if targets and not all(groups):
                diagnostics["POSITIVE_MASTER_GROUP_MISSING"] += len(groups)
    for key, targets in tokens.items():
        if len(targets) > 1:
            diagnostics["AMBIGUOUS_JSON_FINDING_TOKEN"] += len(targets)
        groups = master_keys.get(key, [])
        covered = len(targets) == len(groups) == 1 and all(key) and bool(groups[0])
        counts["positive_tokens_matched" if covered else "positive_tokens_unresolved"] += len(targets)
        if not groups:
            diagnostics["JSON_POSITIVE_TOKEN_WITHOUT_MASTER_ROW"] += len(targets)
            unassigned[key[3]] += len(targets)
    study_classes = Counter({"normal": 0, "non_normal": 0, "unresolved": 0})
    for info in study_info.values():
        groups = info["groups"]
        if "Normal" in groups and (groups != {"Normal"} or info["positive"]):
            diagnostics["NORMAL_PURITY_VIOLATION"] += 1
            study_classes["unresolved"] += 1
        elif groups == {"Normal"}:
            study_classes["normal"] += 1
        elif groups and "" not in groups and info["positive"]:
            study_classes["non_normal"] += 1
        elif groups and "" not in groups:
            study_classes["unresolved"] += 1
            diagnostics["NON_NORMAL_GROUP_WITHOUT_POSITIVE_FINDING"] += 1
        else:
            study_classes["unresolved"] += 1
            diagnostics["STUDY_CATEGORY_UNRESOLVED"] += 1
    _require(sum(row_classes.values()) == len(master) and sum(study_classes.values()) == len(studies)
             and counts["positive_tokens_matched"] + counts["positive_tokens_unresolved"] == counts["positive_tokens"])
    return {"counts": dict(counts), "row_classes": dict(row_classes), "study_classes": dict(study_classes),
            "diagnostics": [{"code": k, "count": v} for k, v in sorted(diagnostics.items())],
            "direct_source_pairs": [{"source_category": g, "finding_label": label, "rows": n}
                                    for (g, label), n in sorted(pairs.items())],
            "all_source_pairs": [{"source_category": g, "finding_label": label, "rows": n}
                                 for (g, label), n in sorted(all_pairs.items())],
            "unassigned_positive_labels": [{"finding_label": label, "tokens": n}
                                           for label, n in sorted(unassigned.items())],
            "selected_heads": selected_heads,
            "remaining_requirements": ["ADMITTED_ORIGINAL_POPULATION_INVENTORY", "SOURCE_FORMAT_AUTHORITY",
                                       "NEGATIVE_ROW_CLASS_CONTRACT_MISSING", "NORMATIVE_TAXONOMY_RELEASE_COMPATIBILITY",
                                       "ORIGINAL_SOURCE_QC_WHOLE_HEAD_SHARED_ACCEPTANCE"]}


def inspect_source_join(*, capture, out, code_execution):
    """Run the existing strict CSV reader on captured synthetic files through S01."""
    try:
        return _inspect(capture, out, code_execution)
    except Exception:  # noqa: BLE001 - never expose private decoder keys, paths or rows
        raise BindingError("Synthetic source join refused; preserve all local inputs and evidence") from None


def _inspect(capture, out, execution):
    _require(isinstance(execution, CodeExecution) and execution.stage == "S01")
    execution.require_unchanged()
    capture, out = _path(capture), _path(out)
    _require(not out.exists() and out != capture)
    snapshot = _Inputs()
    doc = ac._json(snapshot.capture(capture, decode=True))
    _require(isinstance(doc, dict) and set(doc) == ({"schema", "scope", "join", "decoder_sha256", "inputs"}
             | ({"normative"} if doc.get("schema") == "cxr_audit.synthetic_source_join_capture/2" else set()))
             and doc["schema"] in {"cxr_audit.synthetic_source_join_capture/1", "cxr_audit.synthetic_source_join_capture/2"}
             and doc["scope"] == "synthetic_train_only" and doc["join"] == JOIN)
    inputs = doc["inputs"]
    _require(isinstance(inputs, dict) and set(inputs) == {"manifest", "config", "binding", "annotations", "master", "split_index"})
    paths = {}
    for name, ref in inputs.items():
        _require(isinstance(ref, dict) and set(ref) == {"path", "sha256", "bytes"}
                 and is_sha256(ref["sha256"]) and type(ref["bytes"]) is int and ref["bytes"] > 0)
        paths[name] = _path(ref["path"])
    _require(len(set(paths.values()) | {capture, out}) == 8
             and not any(out.is_relative_to(p.parent) for p in paths.values()))
    decoder = Path(__file__).with_name("padchest_gr.py")
    snapshot.capture(decoder, digest=doc["decoder_sha256"])

    def raw(name):
        ref = inputs[name]
        return snapshot.capture(paths[name], digest=ref["sha256"], size=ref["bytes"], decode=True)

    manifest = ac._json(raw("manifest"))
    _require(manifest.get("stage") == "S01" and manifest.get("scope") == "train_only"
             and manifest.get("status") == "BUILT_NOT_YET_ANALYSIS_ELIGIBLE"
             and manifest.get("heads_status") == "CANDIDATE_NOT_FROZEN")
    _require(manifest["files"]["B_padchest_gr.config.json"] == inputs["config"]["sha256"])
    config, binding = ac._json(raw("config")), ac._json(raw("binding"))
    _require(config["bindings_sha256"] == inputs["binding"]["sha256"]
             == manifest["publication_identity"]["source_binding_sha256"]
             and config["dataset_version"] == binding["runtime"]["dataset_version"]
             and binding["cohort"] == "padchest_gr")
    runtime = binding["runtime"]
    contract = runtime["training_source_contract"]
    _require(contract["scope"] == "train_only" and contract["schema"] == "cxr_audit.padchest_training_sources/1"
             and all(inputs["split_index"][k] == contract["split_index"][k] for k in ("sha256", "bytes")))
    raw("split_index")
    index = _csv(paths["split_index"], columns=SPLIT_INDEX_COLUMNS)
    admitted, patients, images = {}, {}, set()
    for row in index:
        _require(all(row.values()) and row["split"] in {"train", "validation", "test"}
                 and row["StudyID"] not in admitted and row["ImageID"] not in images)
        _require(patients.setdefault(row["PatientID"], row["split"]) == row["split"])
        admitted[row["StudyID"]] = row
        images.add(row["ImageID"])
    train = {sid: row for sid, row in admitted.items() if row["split"] == "train"}
    _require(train)
    for name, role in (("annotations", "annotations"), ("master", "patient_mapping")):
        _require(all(inputs[name][k] == runtime["sources"][role][k] for k in ("sha256", "bytes")))
    studies = ac._json(raw("annotations"))
    _require(isinstance(studies, list) and len(studies) == len(train)
             and {study["StudyID"] for study in studies} == set(train)
             and all(study["ImageID"] == train[study["StudyID"]]["ImageID"] for study in studies))
    raw("master")
    master = _csv(paths["master"], runtime.get("master_member"))
    _require(all(row.get("StudyID") in train and all(row.get(k) == train[row["StudyID"]][k]
                 for k in SPLIT_INDEX_COLUMNS) for row in master))
    result = compare_source_rows(studies, master, manifest["head_definitions"])
    report = {"schema": "cxr_audit.synthetic_source_join_inspection/1", "scope": "synthetic_train_only",
              "status": "SOURCE_JOIN_INSPECTED_NOT_ACCEPTED", "code_execution": execution.record(),
              "capture_sha256": snapshot.files[capture][0], "input_bindings":
              {k: {f: inputs[k][f] for f in ("sha256", "bytes")} for k in inputs}, **result,
              "decoder_sha256": doc["decoder_sha256"], "original_release_authenticated": False,
              "release_compatibility_verified": False, "population_completeness_verified": False,
              "limitations": ["Declared synthetic population consistency is not original-source authentication",
                              "Captured before/after rechecks are not an atomic filesystem snapshot",
                              "NEGATIVE_ROW_CLASS_CONTRACT_MISSING counts unclassified-row reasons, not known negative rows"],
              "frozen_head_file_written": False, "analysis_eligible": False, "upload_authorized": False}

    if doc["schema"] == "cxr_audit.synthetic_source_join_capture/2":
        from cxr_audit.data.pinned_relation import extend_relation

        report.update(extend_relation(doc=doc, snapshot=snapshot, manifest=manifest,
                                      binding=binding, manifest_raw=raw("manifest"),
                                      manifest_path=paths["manifest"], joined=result))

    def verify():
        execution.require_unchanged()
        snapshot.verify()

    ac._publish_new(out, report, verify)
    return {k: report[k] for k in ("schema", "scope", "status", "counts", "diagnostics", "analysis_eligible",
                                   "original_release_authenticated", "release_compatibility_verified",
                                   "frozen_head_file_written", "upload_authorized")}
