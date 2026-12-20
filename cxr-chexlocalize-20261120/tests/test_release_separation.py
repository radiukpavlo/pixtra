"""Generated C0 controls, authored NOT_RUN; no original source or B fixtures."""
from __future__ import annotations

import builtins
import copy
import importlib
import io
import json
import socket
import subprocess
from collections import Counter
from dataclasses import FrozenInstanceError, asdict, fields, is_dataclass, replace
from hashlib import sha256
from pathlib import Path

import pytest

from cxr_audit.data import padchest_gr
from cxr_audit.data import release_contract as kernel
from cxr_audit.data import release_separation as planner

ORIGIN = "synthetic_fixture"
WHITE = "INVENTED C01: exact whitelist sentence."
OTHER = "INVENTED C01: explicit non-whitelist observation."
PUBLIC = "contracts/source_taxonomy/padchest_gr/arxiv_2411.05085v1"
PINS = {
    "table_a1": (f"{PUBLIC}/Table_A1.html", 44853,
                 "f78c1191c77a6cf4fb104459a9d772f2ddeb0a204fe458fd30aff43185119e58"),
    "memberships": (f"{PUBLIC}/expected_memberships.json", 5195,
                    "41f8b0fea80698222660788fa4832fdbcf3bd697161d5072bc9baadfaa8973d5"),
    "split_policy": ("configs/splits.yaml", 1080,
                     "7afb973ead281f74ee6f2508eb6b72aa872ac427731ad291c4bce7796f3575df"),
}


@pytest.fixture(scope="module")
def references():
    root = Path(__file__).resolve().parents[1]
    result = {}
    for name, (relative, size, digest) in PINS.items():
        raw = (root / relative).read_bytes()
        assert len(raw) == size and sha256(raw).hexdigest() == digest
        result[name] = raw
    return result


@pytest.fixture
def document(references):
    positive = json.loads(references["memberships"])["positive_categories"]
    return {
        "schema": "cxr_audit.generated_release_contract/1", "scope": "generated_only",
        "identifier_domain": "exact_nonempty_utf8_text",
        "split_mapping": [{"source": source, "target": target} for source, target in (
            ("fixture-train", "train"), ("fixture-validation", "validation"), ("fixture-test", "test"))],
        "study_image_cardinality": "one_to_one", "join_cardinality": "many_master_to_one_annotation",
        "assertion_encoding": "boolean_present_absent", "evidence_encoding": "reviewed_or_released_e2l",
        "release_label_inventory": sorted({token for row in positive for token in row["finding_labels"]}),
        "release_inventory_complete": True,
        "heads": [
            {"id": "fixture_core", "kind": "core", "source_category": None, "tokens": ["scoliosis"]},
            {"id": "fixture_spine", "kind": "category", "source_category": "Scoliosis", "tokens": ["scoliosis"]},
            {"id": "fixture_heart", "kind": "category", "source_category": "Cardiomegaly",
             "tokens": ["cardiomegaly", "pericardial effusion"]},
        ],
        "negative_whitelist": [{"sentence": WHITE, "labels": ["scoliosis"]}],
        "normal_eligibility": "UNBOUND", "primary_policy": "tiered_negatives_v3",
        "sensitivity_policy": "whitelist_only",
    }


def contract(document, references):
    return kernel.validate_contract(document, expected_origin=ORIGIN, **references)


def master(ordinal=0, *, study="generated-train-study", image="generated-train-image",
           patient="generated-train-patient", split="fixture-train"):
    return {"ordinal": ordinal, "study": study, "image": image, "patient": patient, "split": split}


def finding(*, assertion=False, evidence="released_e2l", sentence=OTHER, tokens=1):
    return {"assertion": assertion, "evidence": evidence, "sentence": sentence,
            "tokens": [{"label": "scoliosis", "category": "Scoliosis"} for _ in range(tokens)]}


def annotation(ordinal=0, *, study="generated-train-study", image="generated-train-image"):
    return {"ordinal": ordinal, "study": study, "image": image, "findings_complete": True,
            "normal_syntax": False, "findings": [finding()]}


def invoke(records, annotations, spec, labels=None, **keywords):
    return planner.plan_generated_separation(records, annotations, expected_origin=ORIGIN,
                                             contract=spec, validation_labels=labels, **keywords)


def refused(call, code):
    with pytest.raises(planner.SeparationPlanError) as caught:
        call()
    assert caught.value.args == (code,)
    assert vars(caught.value) == {}
    assert isinstance(caught.value, PermissionError)
    return caught.value


class Trap:
    def __getattribute__(self, name):
        raise AssertionError("annotation/argument touched")


def c01():
    records = [master(), master(1)]
    labels = {}
    for stratum, values in (("positive", [1, 0, None]), ("negative", [0, 0]),
                            ("indeterminate", [0, None])):
        for n in range(3):
            patient = f"generated-{stratum}-{n}"
            labels[patient] = list(values)
            records.append(master(len(records), study="study-" + patient, image="image-" + patient,
                                  patient=patient, split="fixture-validation"))
    records.append(master(11, study="generated-test-study", image="generated-test-image",
                          patient="generated-test-patient", split="fixture-test"))
    annotations = [annotation()]
    annotations[0]["findings"] = [finding(evidence="reviewed", sentence=WHITE, tokens=2), finding()]
    for row in records[2:]:
        item = annotation(len(annotations), study=row["study"], image=row["image"])
        item["findings"] = [finding(assertion=True, evidence="reviewed",
                                   sentence="INVENTED C01: other non-whitelist observation.")]
        annotations.append(item)
    return records, annotations, labels


def test_c01_exact_population_projection_and_inverses(document, references):
    records, annotations, labels = c01()
    before = copy.deepcopy((records, annotations, labels))
    result = invoke(records, annotations, contract(document, references), labels)
    assert result.status == "PLANNED_NOT_ADMITTED"
    assert tuple(map(len, (result.domains.rows, result.annotations, result.findings,
                           result.tokens, result.join_edges))) == (12, 11, 12, 13, 12)
    assert tuple(row.ordinals for row in result.domains.index) == (
        (11,), (0, 1), (8,), (9,), (10,), (5,), (6,), (7,), (2,), (3,), (4,))
    projection = result.training_projection
    assert projection.master_ordinals == (0, 1)
    assert projection.annotation_ordinals == (0,)
    assert projection.finding_keys == ((0, 0), (0, 1))
    assert projection.token_keys == ((0, 0, 0), (0, 0, 1), (0, 1, 0))
    assert projection.join_edges == ((0, 0), (1, 0))
    assert projection.primary_released_e2l_occurrences == ((0, 1, 0),)
    assert projection.whitelist_negative_occurrences == ((0, 0, 0), (0, 0, 1))
    assert result.join_edges == ((0, 0), (1, 0), *((m, m - 1) for m in range(2, 12)))
    assert result.selected_heads == ("fixture_core", "fixture_spine", "fixture_heart")
    assert all(value == "SIMULATED_MAPPING_COMPLETE" for _, value in result.head_coverage)
    assert (records, annotations, labels) == before


@pytest.mark.parametrize(("assertion", "evidence", "sentence", "primary", "white"), [
    (False, "released_e2l", OTHER, True, False), (False, "released_e2l", WHITE, True, True),
    (False, "reviewed", WHITE, False, True), (True, "reviewed", WHITE, False, False),
    (True, "released_e2l", WHITE, True, False),
])
def test_c02_c04_independent_routes(document, references, assertion, evidence, sentence, primary, white):
    item = annotation()
    item["findings"] = [finding(assertion=assertion, evidence=evidence, sentence=sentence)]
    result = invoke([master()], [item], contract(document, references))
    assert result.status == "PLANNED_NOT_ADMITTED"
    assert result.training_projection.primary_released_e2l_occurrences == (((0, 0, 0),) if primary else ())
    assert result.training_projection.whitelist_negative_occurrences == (((0, 0, 0),) if white else ())


@pytest.mark.parametrize("slot", ["identifier_domain", "split_mapping", "study_image_cardinality",
    "join_cardinality", "assertion_encoding", "evidence_encoding", "release_label_inventory"])
def test_c05_contract_gap_precedes_annotation_trap(document, references, slot):
    document[slot] = None
    refused(lambda: invoke([master()], [Trap()], contract(document, references)), "C0_DOMAIN_NOT_READY")


@pytest.mark.parametrize("fault", ["missing_strata", "unknown_split", "empty_id", "no_train", "patient_conflict",
                                   "missing_id", "incomplete_inventory", "head_gap", "whitelist_gap"])
def test_c05_domain_gaps(document, references, fault):
    rows = [master()]
    if fault == "missing_strata":
        rows.append(master(1, study="v", image="vi", patient="vp", split="fixture-validation"))
    elif fault == "unknown_split":
        rows[0]["split"] = "unbound"
    elif fault == "empty_id":
        rows[0]["image"] = " "
    elif fault == "no_train":
        rows[0]["split"] = "fixture-test"
    elif fault == "patient_conflict":
        rows.append(master(1, study="x", image="xi", split="fixture-test"))
    elif fault == "missing_id":
        del rows[0]["study"]
    elif fault == "incomplete_inventory":
        document["release_inventory_complete"] = False
    elif fault == "head_gap":
        document["heads"][0]["tokens"] = ["not-in-inventory"]
    else:
        document["negative_whitelist"][0]["labels"] = ["not-in-inventory"]
    refused(lambda: invoke(rows, [Trap()], contract(document, references)), "C0_DOMAIN_NOT_READY")


@pytest.mark.parametrize(("cardinality", "join_gap", "code"), [
    ("one_to_one", False, "C0_DOMAIN_NOT_READY"),
    ("one_to_many", False, "C0_LEGACY_INDEX_UNREPRESENTABLE"),
    ("one_to_many", True, "C0_LEGACY_INDEX_UNREPRESENTABLE"),
])
def test_c06_cardinality_precedence(document, references, cardinality, join_gap, code):
    document["study_image_cardinality"] = cardinality
    if join_gap:
        document["join_cardinality"] = None
    rows = [master(), master(1, image="second-image")]
    refused(lambda: invoke(rows, [Trap()], contract(document, references)), code)


@pytest.mark.parametrize("many", [False, True])
def test_c07_join_cardinality_keeps_all_occurrences(document, references, many):
    rows, annotations, labels = c01()
    annotations.append(annotation(11))
    if many:
        document["join_cardinality"] = "many_master_to_many_annotation"
    result = invoke(rows, annotations, contract(document, references), labels)
    assert len(result.annotations) == 12 and len(result.join_edges) == 14
    if many:
        assert result.training_projection.annotation_ordinals == (0, 11)
        assert result.training_projection.join_edges == ((0, 0), (0, 11), (1, 0), (1, 11))
    else:
        assert result.training_projection is None and result.status == "WITHHELD_NOT_ADMITTED"


@pytest.mark.parametrize("identity", ["orphan", "", None])
def test_c08_unlinked_annotations_are_not_dropped(document, references, identity):
    items = [annotation(), annotation(1, study=identity)]
    result = invoke([master()], items, contract(document, references))
    assert result.status == "WITHHELD_NOT_ADMITTED" and len(result.annotations) == 2
    assert len(result.findings) == len(result.tokens) == 2
    assert result.annotation_join[1][1] == ("NO_LINK" if identity else "UNBOUND_JOIN")


def test_c09_contradictions_keep_both_without_winner(document, references):
    item = annotation()
    item["findings"] = [finding(assertion=True, evidence="reviewed"), finding(evidence="reviewed")]
    result = invoke([master()], [item], contract(document, references))
    assert result.status == "PLANNED_NOT_ADMITTED"
    assert tuple(row.assertion for row in result.findings) == (True, False)
    assert result.training_projection.token_keys == ((0, 0, 0), (0, 1, 0))


class KeyTrap(str):
    armed = False

    def __hash__(self):
        if self.armed:
            raise AssertionError("key hashed")
        return super().__hash__()

    def __eq__(self, other):
        if self.armed:
            raise AssertionError("key compared")
        return super().__eq__(other)


@pytest.mark.parametrize("location", ["record", "annotation", "finding", "token", "labels"])
def test_c10_exact_key_guard_before_hash_or_equality(document, references, location):
    rows, items, labels = [master()], [annotation()], None
    key = KeyTrap("ordinal" if location in {"record", "annotation"} else "tokens")
    if location == "record":
        rows[0] = {key: 0}
    elif location == "annotation":
        items[0] = {key: 0, "findings": []}
    elif location == "finding":
        items[0]["findings"] = [{key: []}]
    elif location == "token":
        items[0]["findings"][0]["tokens"] = [{key: None}]
    else:
        labels = {key: [1]}
    spec = contract(document, references)
    key.armed = True
    try:
        refused(lambda: invoke(rows, items, spec, labels), "C0_INPUT_TYPE_REFUSED")
    finally:
        key.armed = False


@pytest.mark.parametrize("mode", [None, True, "actual", "wrong"])
def test_c11_mode_before_argument_access(mode):
    refused(lambda: planner.plan_generated_separation(Trap(), Trap(), expected_origin=mode,
            contract=Trap(), validation_labels=Trap()), "C0_MODE_REFUSED")


@pytest.mark.parametrize("case", ["records_type", "records_empty", "records65", "annotations_type",
                                  "annotations65", "labels_type", "labels65", "contract_type"])
def test_c12_top_level_precedence(document, references, case):
    rows, items, labels, spec = [master()], [annotation()], None, contract(document, references)
    code = "C0_INPUT_TYPE_REFUSED"
    if case == "records_type":
        rows = Trap()
    elif case == "records_empty":
        rows, code = [], "C0_LIMIT_REFUSED"
    elif case == "records65":
        rows, items, code = [Trap()] * 65, Trap(), "C0_LIMIT_REFUSED"
    elif case == "annotations_type":
        items, spec = Trap(), Trap()
    elif case == "annotations65":
        items, code = [Trap()] * 65, "C0_LIMIT_REFUSED"
    elif case == "labels_type":
        labels = Trap()
    elif case == "labels65":
        labels, code = {str(i): Trap() for i in range(65)}, "C0_LIMIT_REFUSED"
    else:
        spec, code = Trap(), "C0_CONTRACT_REFUSED"
    refused(lambda: invoke(rows, items, spec, labels), code)


@pytest.mark.parametrize(("key", "value"), [("ordinal", True), ("ordinal", 1), ("study", True),
                                          ("image", []), ("extra", None)])
def test_c13_record_shape(document, references, key, value):
    row = master()
    row[key] = value
    refused(lambda: invoke([row], [annotation()], contract(document, references)), "C0_INPUT_TYPE_REFUSED")


@pytest.mark.parametrize(("value", "code"), [([], "C0_INPUT_TYPE_REFUSED"), ([True], "C0_INPUT_TYPE_REFUSED"),
    ([2], "C0_INPUT_TYPE_REFUSED"), (["1"], "C0_INPUT_TYPE_REFUSED"), ([1] * 33, "C0_LIMIT_REFUSED")])
def test_c14_bad_label_vectors(document, references, value, code):
    rows, items, labels = c01()
    labels[next(iter(labels))] = value
    refused(lambda: invoke(rows, items, contract(document, references), labels), code)


def test_c14_vector32_and_patient64_shape_boundary(document, references):
    rows, items, labels = c01()
    labels = {key: value + [0] * (32 - len(value)) for key, value in labels.items()}
    assert invoke(rows, items, contract(document, references), labels).status == "PLANNED_NOT_ADMITTED"
    rows = [master()] + [master(i + 1, study=f"v{i}", image=f"vi{i}", patient=f"vp{i}",
                               split="fixture-validation") for i in range(63)]
    labels = {f"vp{i}": [1] for i in range(64)}
    refused(lambda: invoke(rows, [Trap()], contract(document, references), labels), "C0_DOMAIN_NOT_READY")


@pytest.mark.parametrize(("population", "count", "refuses"), [
    ("findings", 256, False), ("findings", 257, True),
    ("tokens", 1024, False), ("tokens", 1025, True), ("per_finding", 256, False), ("per_finding", 257, True),
])
def test_c15_c16_independent_caps(document, references, population, count, refuses):
    item = annotation()
    if population == "findings":
        item["findings"] = [finding() for _ in range(count)]
    elif population == "tokens":
        item["findings"] = [finding(tokens=256) for _ in range(4)]
        if count == 1025:
            item["findings"].append(finding())
    else:
        item["findings"] = [finding(tokens=count)]

    def call():
        return invoke([master()], [item], contract(document, references))

    if refuses:
        refused(call, "C0_LIMIT_REFUSED")
    else:
        assert call().status == "PLANNED_NOT_ADMITTED"


@pytest.mark.parametrize(("field", "size", "code"), [
    ("study", 1024, None), ("study", 1025, "C0_LIMIT_REFUSED"),
    ("sentence", 8192, None), ("sentence", 8193, "C0_LIMIT_REFUSED"),
    ("evidence", 1025, "C0_LIMIT_REFUSED"), ("label", 1025, "C0_LIMIT_REFUSED"),
])
def test_c17_text_limits(document, references, field, size, code):
    row, item = master(), annotation()
    if field == "study":
        row[field] = item[field] = "x" * size
    elif field in {"sentence", "evidence"}:
        item["findings"][0][field] = "x" * size
    else:
        item["findings"][0]["tokens"][0][field] = "x" * size

    def call():
        return invoke([row], [item], contract(document, references))

    if code:
        refused(call, code)
    else:
        assert call().status == "PLANNED_NOT_ADMITTED"


@pytest.mark.parametrize(("payload", "value", "code"), [
    ("document", b"x" * 65537, "C0_CONTRACT_REFUSED"),
    ("table_a1", b"x" * 65537, "C0_LIMIT_REFUSED"),
    ("document", b"[", "C0_INPUT_TYPE_REFUSED"),
    ("document", b"[" * 100, "C0_LIMIT_REFUSED"),
    ("memberships", b"not-a-reference", "C0_CONTRACT_REFUSED"),
    ("split_policy", None, "C0_CONTRACT_REFUSED"),
])
def test_c17_retained_payloads(document, references, payload, value, code):
    spec = replace(contract(document, references), **{payload: value})
    refused(lambda: invoke([master()], [Trap()], spec), code)


def test_c17_invalid_utf8(document, references):
    row = master(study="\ud800")
    refused(lambda: invoke([row], [Trap()], contract(document, references)), "C0_INPUT_TYPE_REFUSED")


@pytest.mark.parametrize("normal", [False, True, None])
def test_c18_inert_normal_flag_equal_whole_plans(document, references, normal):
    spec = contract(document, references)
    baseline = invoke([master()], [annotation()], spec)
    item = annotation()
    item["normal_syntax"] = normal
    assert invoke([master()], [item], spec) == baseline
    assert item["normal_syntax"] is normal


@pytest.mark.parametrize("gap", ["label", "category", "conflict", "assertion", "evidence", "complete",
                                 "empty_findings", "empty_tokens"])
def test_c19_c34_whole_withholding(document, references, gap):
    item = annotation()
    if gap in {"label", "category", "conflict"}:
        token = item["findings"][0]["tokens"][0]
        token["label" if gap == "label" else "category"] = "unknown" if gap != "conflict" else "Cardiomegaly"
    elif gap in {"assertion", "evidence"}:
        item["findings"][0][gap] = None if gap == "assertion" else "unknown"
    elif gap == "complete":
        item["findings_complete"] = False
    elif gap == "empty_findings":
        item["findings"] = []
    else:
        item["findings"][0]["tokens"] = []
    spec = contract(document, references)
    result = invoke([master()], [item], spec)
    assert result.status == "WITHHELD_NOT_ADMITTED" and result.training_projection is None
    assert result.domains.complete and result.domains.index[0].ordinals == (0,)
    for population in (result.master_assignments, result.annotation_assignments, result.finding_assignments,
                       result.token_assignments, result.edge_assignments):
        assert all(role == "WITHHELD" for _, role in population)
    item["normal_syntax"] = True
    assert invoke([master()], [item], spec) == result


def test_c20_no_nontrain_projection(document, references):
    rows, items, labels = c01()
    for item in items[1:]:
        item["findings"] = [finding(sentence=WHITE)]
    result = invoke(rows, items, contract(document, references), labels)
    assert len(result.primary_released_e2l_occurrences) == 11
    assert len(result.whitelist_negative_occurrences) == 12
    assert result.training_projection.primary_released_e2l_occurrences == ((0, 1, 0),)
    assert result.training_projection.whitelist_negative_occurrences == ((0, 0, 0), (0, 0, 1))


def test_c21_defensive_role_graph(document, references):
    rows, _items, labels = c01()
    domain = kernel.project_domains(rows, expected_origin=ORIGIN, contract=contract(document, references),
                                    validation_labels=labels)
    refused(lambda: planner._assign_complete_roles(domain, (0,), ((0, 0), (2, 0))), "C0_LINEAGE_REFUSED")


def test_c22_recomputed_domain_drift(document, references, monkeypatch):
    spec = contract(document, references)
    actual = kernel.reconcile_candidate([master()], [annotation()], expected_origin=ORIGIN, contract=spec)
    changed = replace(actual, domains=replace(actual.domains, contract_binding="divergent"))
    monkeypatch.setattr(kernel, "reconcile_candidate", lambda *a, **k: changed)
    refused(lambda: invoke([master()], [annotation()], spec), "C0_LINEAGE_REFUSED")


@pytest.mark.parametrize("case", ["binding", "leakage", "rows", "train", "sealed", "bad_counts", "shape"])
def test_c23_c24_defensive_legacy_returns(document, references, monkeypatch, case):
    original = padchest_gr.validate_split_index

    def corrupt(rows):
        if case in {"binding", "leakage"}:
            cls = padchest_gr.BindingError if case == "binding" else padchest_gr.LeakageError
            raise cls("INVENTED_PRIVATE_ERROR")
        by_study, sealed, train = original(rows)
        if case == "rows":
            by_study[next(iter(by_study))] = {**rows[0], "ImageID": "substituted"}
        elif case == "train":
            train = {"substituted"}
        elif case == "sealed":
            sealed = {"test": 1}
        elif case == "bad_counts":
            sealed = {"test": True}
        else:
            return []
        return by_study, sealed, train

    spec = contract(document, references)
    monkeypatch.setattr(padchest_gr, "validate_split_index", corrupt)
    refused(lambda: invoke([master()], [Trap()], spec), "C0_LINEAGE_REFUSED")


@pytest.mark.parametrize("population", ["master", "annotation", "finding", "token", "edge", "head", "projection"])
def test_c25_conservation_same_count_corruption(document, references, population):
    rows, items = [master()], [annotation()]
    spec = contract(document, references)
    result = invoke(rows, items, spec)
    candidate = kernel.reconcile_candidate(rows, items, expected_origin=ORIGIN, contract=spec)
    changes = {
        "master": {"master_assignments": ((99, "TRAIN"),)},
        "annotation": {"annotation_assignments": ((99, "TRAIN"),)},
        "finding": {"finding_assignments": (((0, 99), "TRAIN"),)},
        "token": {"token_assignments": (((0, 0, 99), "TRAIN"),)},
        "edge": {"edge_assignments": (((0, 99), "TRAIN"),)},
        "head": {"selected_heads": ("substituted", *result.selected_heads[1:])},
        "projection": {"training_projection": replace(result.training_projection, token_keys=((0, 0, 99),))},
    }
    corrupted = replace(result, **changes[population])
    refused(lambda: planner._check_conservation(corrupted, rows, items, candidate), "C0_CONSERVATION_REFUSED")


def test_c26_exact_many_to_many_4096_edges(document, references):
    document["join_cardinality"] = "many_master_to_many_annotation"
    result = invoke([master(i) for i in range(64)], [annotation(i) for i in range(64)],
                    contract(document, references))
    assert result.status == "PLANNED_NOT_ADMITTED"
    assert result.join_edges == tuple((m, a) for m in range(64) for a in range(64))
    assert len(result.training_projection.join_edges) == 4096
    assert len(result.findings) == len(result.tokens) == 64


@pytest.mark.parametrize("keyword", ["candidate", "count", "context", "output"])
def test_c27_no_saved_candidate_interface(keyword):
    with pytest.raises(TypeError):
        planner.plan_generated_separation(Trap(), Trap(), expected_origin=Trap(), contract=Trap(),
                                          **{keyword: Trap()})


def test_c27_required_mode_keyword():
    with pytest.raises(TypeError):
        planner.plan_generated_separation(Trap(), Trap(), contract=Trap())


ERROR_MAP = {
    "KERNEL_ORIGIN_REFUSED": "C0_MODE_REFUSED", "KERNEL_FIELDS_REFUSED": "C0_INPUT_TYPE_REFUSED",
    "KERNEL_INPUT_TYPE_REFUSED": "C0_INPUT_TYPE_REFUSED", "KERNEL_LIMIT_REFUSED": "C0_LIMIT_REFUSED",
    "KERNEL_TEXT_REFUSED": "C0_INPUT_TYPE_REFUSED", "KERNEL_REFERENCE_REFUSED": "C0_CONTRACT_REFUSED",
    "KERNEL_CONTRACT_REFUSED": "C0_CONTRACT_REFUSED", "KERNEL_POLICY_REFUSED": "C0_CONTRACT_REFUSED",
    "KERNEL_ORDINALS_REFUSED": "C0_INPUT_TYPE_REFUSED", "KERNEL_STRATA_REFUSED": "C0_DOMAIN_NOT_READY",
    "KERNEL_CONSERVATION_REFUSED": "C0_CONSERVATION_REFUSED",
}


@pytest.mark.parametrize(("reason", "expected"), list(ERROR_MAP.items()))
def test_c28_all_kernel_error_mappings(document, references, monkeypatch, reason, expected):
    spec = contract(document, references)

    def fail(*args, **kwargs):
        raise kernel.KernelError(reason)

    monkeypatch.setattr(kernel, "project_domains", fail)
    error = refused(lambda: invoke([master()], [Trap()], spec), expected)
    assert error.__suppress_context__


@pytest.mark.parametrize("case", ["unknown", "empty", "multiple", "trap"])
def test_c28_unknown_reasons_not_stringified(document, references, monkeypatch, case):
    spec = contract(document, references)
    args = {"unknown": ("UNKNOWN",), "empty": (), "multiple": ("x", "y")}

    def fail(*unused, **ignored):
        raise kernel.KernelError(*(args[case] if case != "trap" else (Trap(),)))

    monkeypatch.setattr(kernel, "project_domains", fail)
    refused(lambda: invoke([master()], [Trap()], spec), "C0_KERNEL_REFUSED")


@pytest.mark.parametrize("seam", ["project_domains", "reconcile_candidate", "validate_split_index"])
@pytest.mark.parametrize("kind", ["runtime", "type", "os"])
def test_c29_unexpected_exceptions_propagate(document, references, monkeypatch, seam, kind):
    spec = contract(document, references)
    error = {"runtime": RuntimeError, "type": TypeError, "os": OSError}[kind]("INVENTED_FAILURE")

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(padchest_gr if seam == "validate_split_index" else kernel, seam, fail)
    with pytest.raises(type(error)) as caught:
        invoke([master()], [annotation()], spec)
    assert caught.value is error


def test_c30_no_io_in_call_window(document, references, monkeypatch):
    spec = contract(document, references)
    rows, items = [master()], [annotation()]

    def trap(*args, **kwargs):
        raise AssertionError("I/O during pure call")

    with monkeypatch.context() as guarded:
        for obj, name in ((builtins, "open"), (io, "open"), (socket, "socket"),
                          (subprocess, "Popen"), (importlib, "import_module"), (builtins, "__import__")):
            guarded.setattr(obj, name, trap)
        result = invoke(rows, items, spec)
    assert result.status == "PLANNED_NOT_ADMITTED"


def test_c31_owned_records_and_labels_after_s3(document, references, monkeypatch):
    rows, items, labels = c01()
    original = kernel.project_domains

    def mutate(snapshot, **kwargs):
        assert snapshot is not rows and snapshot[0] is not rows[0]
        assert kwargs["validation_labels"] is not labels
        rows[0]["study"] = "caller-mutated"
        labels.clear()
        return original(snapshot, **kwargs)

    spec = contract(document, references)
    monkeypatch.setattr(kernel, "project_domains", mutate)
    assert invoke(rows, items, spec, labels).training_projection.master_ordinals == (0, 1)


def test_c31_owned_annotations_after_s6(document, references, monkeypatch):
    rows, items = [master()], [annotation()]
    original = kernel.reconcile_candidate

    def mutate(snapshot, annotations, **kwargs):
        assert annotations is not items and annotations[0] is not items[0]
        items[0]["findings"] = [Trap()] * 257
        return original(snapshot, annotations, **kwargs)

    spec = contract(document, references)
    monkeypatch.setattr(kernel, "reconcile_candidate", mutate)
    assert len(invoke(rows, items, spec).findings) == 1


def test_c31_recheck_not_yet_snapshotted_annotations(document, references, monkeypatch):
    items = [annotation()]
    original = padchest_gr.validate_split_index

    def mutate(index):
        items.extend([Trap()] * 64)
        return original(index)

    monkeypatch.setattr(padchest_gr, "validate_split_index", mutate)
    refused(lambda: invoke([master()], items, contract(document, references)), "C0_LIMIT_REFUSED")


def test_c32_immutable_private_whole_plan_and_fixed_authority(document, references):
    result = invoke([master()], [annotation()], contract(document, references))

    def walk(value):
        if is_dataclass(value):
            assert value.__dataclass_params__.frozen
            for item in fields(value):
                walk(getattr(value, item.name))
        elif type(value) is tuple:
            for item in value:
                walk(item)
        else:
            assert value is None or type(value) in {str, int, bool, bytes}

    walk(result)
    for name in ("accepted", "scientific_admission", "source_authenticated", "read_authorized",
                 "upload_authorized", "training_sources_ready"):
        assert getattr(result, name) is False
    assert result.authorizing_object_count is None and result.real_input_acceptance == "HELD"
    assert result.normal_route == "UNBOUND_NO_SYNTAX_INFERENCE"
    assert result.primary_policy == "tiered_negatives_v3" and result.sensitivity_policy == "whitelist_only"
    assert not any(isinstance(getattr(result, item.name), kernel.ReleaseCandidate) for item in fields(result))
    assert not any(item.name == "sealed" for item in fields(result))
    assert "INVENTED" not in repr(result) and "generated-train" not in repr(result.training_projection)
    assert asdict(result)["findings"][0]["sentence"] == OTHER  # private, not serialization-proof
    with pytest.raises(FrozenInstanceError):
        result.status = "accepted"


def test_c33_retained_document_over_convenience_fields(document, references):
    spec = contract(document, references)
    incomplete = copy.deepcopy(document)
    incomplete["join_cardinality"] = None
    forged = replace(spec, document=json.dumps(incomplete).encode(), unresolved=())
    refused(lambda: invoke([master()], [Trap()], forged), "C0_DOMAIN_NOT_READY")
    complete = replace(spec, unresolved=("CALLER_WRITTEN",), heads=())
    assert len(invoke([master()], [annotation()], complete).selected_heads) == 3


def test_c33_conflicting_split_mapping_forged_bytes(document, references):
    spec = contract(document, references)
    document["split_mapping"][1]["source"] = "fixture-train"
    with pytest.raises(kernel.KernelError):
        contract(document, references)
    forged = replace(spec, document=json.dumps(document).encode())
    refused(lambda: invoke([master()], [Trap()], forged), "C0_CONTRACT_REFUSED")


def test_c35_new_call_recomputes_changed_inputs(document, references):
    spec = contract(document, references)
    items = [annotation()]
    first = invoke([master()], items, spec)
    items[0]["findings"][0]["tokens"][0]["label"] = "uncovered"
    second = invoke([master()], items, spec)
    assert first.status == "PLANNED_NOT_ADMITTED" and second.status == "WITHHELD_NOT_ADMITTED"
    assert first.contract_binding == second.contract_binding
    assert first.tokens != second.tokens


@pytest.mark.parametrize("fault", ["master_fields", "annotation_fields", "token_keys"])
def test_c25_owned_input_independent_conservation(document, references, fault):
    rows, items = [master()], [annotation()]
    spec = contract(document, references)
    result = invoke(rows, items, spec)
    candidate = kernel.reconcile_candidate(rows, items, expected_origin=ORIGIN, contract=spec)
    assert result.domains == candidate.domains
    owned_rows, owned_items = copy.deepcopy(rows), copy.deepcopy(items)
    if fault == "master_fields":
        owned_rows[0]["study"] = "generated-other-study"
    elif fault == "annotation_fields":
        owned_items[0]["image"] = "generated-other-image"
    else:
        tokens = owned_items[0]["findings"][0]["tokens"]
        tokens.append(copy.deepcopy(tokens[0]))
    # Defensive white-box mismatch, not a claim of public API reachability.
    refused(lambda: planner._check_conservation(result, owned_rows, owned_items, candidate),
            "C0_CONSERVATION_REFUSED")


def test_c25_relation_and_inverse_ordinal_substitution(document, references):
    rows, items = [master(), master(1)], [annotation()]
    spec = contract(document, references)
    result = invoke(rows, items, spec)
    candidate = kernel.reconcile_candidate(rows, items, expected_origin=ORIGIN, contract=spec)
    for field in ("relations", "index"):
        entries = getattr(result.domains, field)
        corrupted = replace(result, domains=replace(result.domains,
            **{field: (replace(entries[0], ordinals=(0, 0)),)}))
        refused(lambda corrupted=corrupted: planner._check_conservation(corrupted, rows, items, candidate),
                "C0_CONSERVATION_REFUSED")
        # Match plan/candidate domains to reach the independent ordinal Counters.
        agreed_candidate = replace(candidate, domains=corrupted.domains)
        refused(lambda corrupted=corrupted, agreed_candidate=agreed_candidate:
                planner._check_conservation(corrupted, rows, items, agreed_candidate),
                "C0_CONSERVATION_REFUSED")
    assert Counter(ordinal for row in result.domains.relations for ordinal in row.ordinals) == Counter((0, 1))


def test_c11_mode_string_subclass_before_access():
    class StringSubclass(str):
        pass

    refused(lambda: planner.plan_generated_separation(Trap(), Trap(), expected_origin=StringSubclass(ORIGIN),
            contract=Trap(), validation_labels=Trap()), "C0_MODE_REFUSED")


@pytest.mark.parametrize("location", ["records", "annotations", "labels", "record", "annotation", "finding", "tokens"])
def test_c12_native_container_subclasses(document, references, location):
    class ListSubclass(list):
        pass

    class DictSubclass(dict):
        pass

    rows, items, labels = [master()], [annotation()], None
    if location == "records":
        rows = ListSubclass(rows)
    elif location == "annotations":
        items = ListSubclass(items)
    elif location == "labels":
        labels = DictSubclass()
    elif location == "record":
        rows[0] = DictSubclass(rows[0])
    elif location == "annotation":
        items[0] = DictSubclass(items[0])
    elif location == "finding":
        items[0]["findings"][0] = DictSubclass(items[0]["findings"][0])
    else:
        items[0]["findings"][0]["tokens"] = ListSubclass()
    refused(lambda: invoke(rows, items, contract(document, references), labels), "C0_INPUT_TYPE_REFUSED")


@pytest.mark.parametrize("location", ["annotation", "finding", "token", "ordinal", "flag", "assertion", "evidence"])
def test_c13_c34_nested_shapes_not_semantic_withholding(document, references, location):
    item = annotation()
    if location == "annotation":
        del item["findings"]
    elif location == "finding":
        item["findings"][0]["unknown"] = None
    elif location == "token":
        item["findings"][0]["tokens"][0]["unknown"] = None
    elif location == "ordinal":
        item["ordinal"] = True
    elif location == "flag":
        item["normal_syntax"] = 1
    elif location == "assertion":
        item["findings"][0]["assertion"] = 0
    else:
        item["findings"][0]["evidence"] = []
    refused(lambda: invoke([master()], [item], contract(document, references)), "C0_INPUT_TYPE_REFUSED")


def test_c13_optional_identity_presence_is_not_filled(document, references, monkeypatch):
    spec = contract(document, references)
    original = kernel.project_domains
    seen = []

    def observe(rows, **kwargs):
        seen.append(copy.deepcopy(rows))
        return original(rows, **kwargs)

    monkeypatch.setattr(kernel, "project_domains", observe)
    refused(lambda: invoke([{"ordinal": 0}], [Trap()], spec), "C0_DOMAIN_NOT_READY")
    refused(lambda: invoke([{"ordinal": 0, "study": None}], [Trap()], spec), "C0_DOMAIN_NOT_READY")
    assert seen == [[{"ordinal": 0}], [{"ordinal": 0, "study": None}]]


@pytest.mark.parametrize(("field", "text", "code"), [
    ("study", "é" * 512, None), ("study", "é" * 513, "C0_LIMIT_REFUSED"),
    ("sentence", "é" * 4096, None), ("sentence", "é" * 4097, "C0_LIMIT_REFUSED"),
    ("category", "é" * 513, "C0_LIMIT_REFUSED"),
])
def test_c17_utf8_byte_bounds_not_character_counts(document, references, field, text, code):
    row, item = master(), annotation()
    if field == "study":
        row[field] = item[field] = text
    elif field == "sentence":
        item["findings"][0][field] = text
    else:
        item["findings"][0]["tokens"][0][field] = text
    spec = contract(document, references)
    if code:
        refused(lambda: invoke([row], [item], spec), code)
    else:
        assert invoke([row], [item], spec).status == "PLANNED_NOT_ADMITTED"


@pytest.mark.parametrize("fault", ["head_id", "heads33", "document_type", "bad_policy", "duplicate_json_key"])
def test_c17_c33_forged_contract_schema(document, references, fault):
    spec = contract(document, references)
    code = "C0_CONTRACT_REFUSED"
    if fault == "head_id":
        document["heads"][0]["id"] = "../invalid"
    elif fault == "heads33":
        document["heads"] = [document["heads"][0]] * 33
        code = "C0_LIMIT_REFUSED"
    elif fault == "document_type":
        refused(lambda: invoke([master()], [Trap()], replace(spec, document=Trap())), code)
        return
    elif fault == "bad_policy":
        document["normal_eligibility"] = "INFERRED"
    else:
        raw = b'{"schema":"x","schema":"y"}'
        refused(lambda: invoke([master()], [Trap()], replace(spec, document=raw)), "C0_INPUT_TYPE_REFUSED")
        return
    forged = replace(spec, document=json.dumps(document).encode())
    refused(lambda: invoke([master()], [Trap()], forged), code)


@pytest.mark.parametrize("population", ["master", "annotation", "finding", "token", "edge"])
@pytest.mark.parametrize("fault", ["missing", "duplicate", "substituted_parent"])
def test_c25_missing_duplicate_and_parent_corruption(document, references, population, fault):
    rows, items, labels = c01()
    spec = contract(document, references)
    plan = invoke(rows, items, spec, labels)
    candidate = kernel.reconcile_candidate(rows, items, expected_origin=ORIGIN, contract=spec, validation_labels=labels)
    name = population + "_assignments"
    assignments = getattr(plan, name)
    if fault == "missing":
        changed = assignments[:-1]
    elif fault == "duplicate":
        changed = (*assignments[:-1], assignments[0])
    else:
        key, role = assignments[-1]
        altered = 999 if type(key) is int else (999, *key[1:])
        changed = (*assignments[:-1], (altered, role))
    corrupted = replace(plan, **{name: changed})
    refused(lambda: planner._check_conservation(corrupted, rows, items, candidate), "C0_CONSERVATION_REFUSED")


def test_c24_legacy_row_mutation_does_not_mutate_expectations(document, references, monkeypatch):
    original = padchest_gr.validate_split_index

    def mutate(rows):
        rows[0]["ImageID"] = "substituted"
        return original(rows)

    monkeypatch.setattr(padchest_gr, "validate_split_index", mutate)
    refused(lambda: invoke([master()], [Trap()], contract(document, references)), "C0_LINEAGE_REFUSED")


@pytest.mark.parametrize("fault", ["findings_complete_none", "missing_tokens", "empty_annotations", "missing_token_label"])
def test_c34_additional_inventories(document, references, fault):
    item = annotation()
    if fault == "findings_complete_none":
        item["findings_complete"] = None
    elif fault == "missing_tokens":
        del item["findings"][0]["tokens"]
    elif fault == "missing_token_label":
        del item["findings"][0]["tokens"][0]["label"]
    spec = contract(document, references)
    if fault == "missing_tokens":
        refused(lambda: invoke([master()], [item], spec), "C0_INPUT_TYPE_REFUSED")
    else:
        result = invoke([master()], [] if fault == "empty_annotations" else [item], spec)
        assert result.status == "WITHHELD_NOT_ADMITTED" and result.training_projection is None
