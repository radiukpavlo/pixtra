"""Generated A-kernel controls; authoring status: NOT_RUN.

Only the three pinned PUBLIC references are read, outside the kernel. Every
record, relation, sentence, label assignment and whitelist entry is invented.
No original release, private capture, producer, facade, CLI or acceptance path
is used. The parent owns execution in the pinned container and final bytes.
"""
from __future__ import annotations

import builtins
import copy
import importlib
import io
import json
import logging
import os
import socket
import subprocess
from collections import Counter
from dataclasses import FrozenInstanceError, fields, is_dataclass, replace
from functools import partial
from hashlib import sha256
from pathlib import Path

import pytest

from cxr_audit.data import release_contract as kernel
from cxr_audit.data import splits, taxonomy_table

ORIGIN = "synthetic_fixture"
CONFORMING = "CONTRACT_SHAPE_CONFORMING"
PUBLIC_ROOT = "contracts/source_taxonomy/padchest_gr/arxiv_2411.05085v1"
REFERENCE_PINS = {
    "table_a1": (f"{PUBLIC_ROOT}/Table_A1.html", 44853,
                 "f78c1191c77a6cf4fb104459a9d772f2ddeb0a204fe458fd30aff43185119e58"),
    "memberships": (f"{PUBLIC_ROOT}/expected_memberships.json", 5195,
                    "41f8b0fea80698222660788fa4832fdbcf3bd697161d5072bc9baadfaa8973d5"),
    "split_policy": ("configs/splits.yaml", 1080,
                     "7afb973ead281f74ee6f2508eb6b72aa872ac427731ad291c4bce7796f3575df"),
}
BOUNDS = {
    "MAX_MASTER": 4096, "MAX_ANNOTATIONS": 4096, "MAX_FINDINGS": 16384,
    "MAX_TOKENS": 65536, "MAX_RELATION_EDGES": 65536, "MAX_HEADS": 32,
    "MAX_INVENTORY": 256, "MAX_TOKENS_PER_FINDING": 256,
    "MAX_STRATA_LABELS": 32, "MAX_DOCUMENT_BYTES": 65536,
    "MAX_REFERENCE_BYTES": 65536, "MAX_IDENTIFIER_BYTES": 1024,
    "MAX_TOKEN_BYTES": 1024, "MAX_SENTENCE_BYTES": 8192,
    "MAX_INPUT_TEXT_BYTES": 16777216,
}
SENTENCE = "INVENTED FIXTURE: explicit absence of scoliosis."
LABEL = "scoliosis"
CATEGORY = "Scoliosis"


def encoded(document):
    return json.dumps(document, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


@pytest.fixture(scope="module")
def references():
    # This is the entire public-file allowlist, not a release/source loader.
    root = Path(__file__).resolve().parents[1]
    result = {}
    for name, (relative, size, digest) in REFERENCE_PINS.items():
        raw = (root / relative).read_bytes()
        assert len(raw) == size
        assert sha256(raw).hexdigest() == digest
        result[name] = raw
    return result


@pytest.fixture
def document(references):
    public = json.loads(references["memberships"])
    categories = {row["source_category"]: row["finding_labels"]
                  for row in public["positive_categories"]}
    return {
        "schema": "cxr_audit.generated_release_contract/1",
        "scope": "generated_only",
        "identifier_domain": "exact_nonempty_utf8_text",
        "split_mapping": [{"source": source, "target": target} for source, target in (
            ("fixture-train", "train"), ("fixture-validation", "validation"),
            ("fixture-test", "test"))],
        "study_image_cardinality": "one_to_one",
        "join_cardinality": "many_master_to_one_annotation",
        "assertion_encoding": "boolean_present_absent",
        "evidence_encoding": "reviewed_or_released_e2l",
        "release_label_inventory": sorted({label for labels in categories.values() for label in labels}),
        "release_inventory_complete": True,
        "heads": [
            {"id": "fixture_core", "kind": "core", "source_category": None, "tokens": [LABEL]},
            {"id": "fixture_spine", "kind": "category", "source_category": CATEGORY,
             "tokens": list(categories[CATEGORY])},
            {"id": "fixture_heart", "kind": "category", "source_category": "Cardiomegaly",
             "tokens": list(categories["Cardiomegaly"])},
        ],
        "negative_whitelist": [{"sentence": SENTENCE, "labels": [LABEL]}],
        "normal_eligibility": "UNBOUND",
        "primary_policy": "tiered_negatives_v3",
        "sensitivity_policy": "whitelist_only",
    }


def bind(document, references):
    return kernel.validate_contract(document, expected_origin=ORIGIN, **references)


@pytest.fixture
def contract(document, references):
    return bind(document, references)


def master(ordinal, *, study="fixture-study", image="fixture-image",
           patient="fixture-patient", split="fixture-train"):
    return {"ordinal": ordinal, "study": study, "image": image, "patient": patient, "split": split}


def finding(*, assertion=True, evidence="reviewed", sentence="INVENTED FIXTURE: observation.",
            tokens=None):
    return {"assertion": assertion, "evidence": evidence, "sentence": sentence,
            "tokens": [{"label": LABEL, "category": CATEGORY}] if tokens is None else tokens}


def annotation(ordinal, *, study="fixture-study", image="fixture-image", findings=None):
    return {"ordinal": ordinal, "study": study, "image": image,
            "findings_complete": True, "normal_syntax": False,
            "findings": [finding()] if findings is None else findings}


@pytest.fixture
def fixture_models():
    records = [master(0), master(1)]  # Two occurrences of one relation, intentionally.
    annotations = [annotation(0)]
    labels = {}
    vectors = {"positive": [1, 0, None], "negative": [0, 0], "indeterminate": [0, None]}
    for stratum, vector in vectors.items():
        for number in range(3):
            patient = f"fixture-{stratum}-{number}"
            study, image = f"fixture-study-{patient}", f"fixture-image-{patient}"
            records.append(master(len(records), study=study, image=image, patient=patient,
                                  split="fixture-validation"))
            annotations.append(annotation(len(annotations), study=study, image=image))
            labels[patient] = list(vector)
    records.append(master(len(records), study="fixture-test-study", image="fixture-test-image",
                          patient="fixture-test-patient", split="fixture-test"))
    annotations.append(annotation(len(annotations), study="fixture-test-study", image="fixture-test-image"))
    return records, annotations, labels


def project(records, contract, labels=None):
    return kernel.project_domains(records, expected_origin=ORIGIN, contract=contract, validation_labels=labels)


def decode(annotations, contract):
    return kernel.decode_generated_findings(annotations, expected_origin=ORIGIN, contract=contract)


def reconcile(records, annotations, contract, labels=None):
    return kernel.reconcile_candidate(records, annotations, expected_origin=ORIGIN,
                                      contract=contract, validation_labels=labels)


def assert_held(result):
    assert result.accepted is False
    assert result.scientific_admission is False
    assert result.source_authenticated is False
    assert result.real_input_acceptance == "HELD"
    assert result.authorizing_object_count is None
    assert result.normal_route == "UNBOUND_NO_SYNTAX_INFERENCE"
    assert result.primary_policy == "tiered_negatives_v3"
    assert result.sensitivity_policy == "whitelist_only"


def assert_domain_units(result, count):
    assert result.record_count == len(result.rows) == count
    assert [row.ordinal for row in result.rows] == list(range(count))
    ordinals = [ordinal for relation in result.relations for ordinal in relation.ordinals]
    assert Counter(ordinals) == Counter(range(count))
    assert result.relation_ordinal_references == count
    assert all(row.disposition in {"UNBOUND_CONTRACT", "MISSING_IDENTIFIER", "UNKNOWN_SPLIT",
                                   "RELATION_CONFLICT", CONFORMING} for row in result.rows)


def assert_finding_units(result, annotations):
    expected_findings = [(a["ordinal"], f) for a in annotations for f in range(len(a["findings"]))]
    expected_tokens = [(a["ordinal"], f, t) for a in annotations
                       for f, item in enumerate(a["findings"]) for t in range(len(item["tokens"]))]
    assert result.annotation_count == len(result.annotations) == len(annotations)
    assert [row.ordinal for row in result.annotations] == list(range(len(annotations)))
    assert result.finding_count == len(result.findings) == len(expected_findings)
    assert [(row.annotation_ordinal, row.finding_ordinal) for row in result.findings] == expected_findings
    assert result.token_count == len(result.tokens) == len(expected_tokens)
    assert [(row.annotation_ordinal, row.finding_ordinal, row.token_ordinal)
            for row in result.tokens] == expected_tokens


def assert_refused(call, *, exact=None):
    # Structural error subcodes are implementation-owned; the public contract
    # requires KernelError and a fixed non-payload KERNEL_* message.
    with pytest.raises(kernel.KernelError) as caught:
        call()
    message = str(caught.value)
    if exact is not None:
        assert message == exact
    else:
        assert message.startswith("KERNEL_")
        assert message.removeprefix("KERNEL_")
        assert all(character in "ABCDEFGHIJKLMNOPQRSTUVWXYZ_0123456789" for character in message)
    assert "INVENTED_SECRET_CANARY" not in message
    assert "fixture-study" not in message
    assert "Traceback" not in message


# The first control is a complete positive fixture, not an exception-only test.
def test_positive_generated_candidate_is_complete_descriptive_and_non_admitting(
        document, references, contract, fixture_models):
    records, annotations, labels = fixture_models
    table = taxonomy_table.parse_category_table(references["table_a1"])
    assert table["Negative"] == ["N/A"]
    assert "Normal" not in table
    assert not contract.unresolved
    assert [(head.id, head.kind, head.source_category, head.tokens) for head in contract.heads] == [
        (head["id"], head["kind"], head["source_category"], tuple(head["tokens"]))
        for head in document["heads"]]
    result = reconcile(records, annotations, contract, labels)
    assert result.complete is True
    assert result.status == "GENERATED_DESCRIPTIVE_CANDIDATE"
    assert result.withheld_reasons == ()
    assert_held(result)
    assert result.domains.complete and result.findings.complete
    assert result.domains.legacy_compatibility == "MODEL_INDEX_COMPATIBLE"
    assert_domain_units(result.domains, len(records))
    assert_finding_units(result.findings, annotations)
    assert all(row.disposition == CONFORMING for row in result.domains.rows)
    assert all(row.disposition == CONFORMING for row in result.findings.tokens)
    assert result.selected_heads == tuple(head["id"] for head in document["heads"])
    assert result.head_coverage == tuple((head, "SIMULATED_MAPPING_COMPLETE") for head in result.selected_heads)
    expected_edges = tuple((row["ordinal"], a["ordinal"]) for row in records for a in annotations
                           if (row["study"], row["image"]) == (a["study"], a["image"]))
    assert result.join_edges == expected_edges
    assert tuple(ordinal for ordinal, _ in result.master_join) == tuple(range(len(records)))
    assert tuple(ordinal for ordinal, _ in result.annotation_join) == tuple(range(len(annotations)))
    assert len(result.join_edges) == len(records) != len(annotations)
    assert result.domains.contract_binding == result.findings.contract_binding == contract.binding


def test_three_genuine_strata_match_registered_pure_algorithm_and_frozen_hash_rule(contract, fixture_models):
    records, _, labels = fixture_models
    strata = {f"padchest_gr/{patient}": splits.patient_stratum(values) for patient, values in labels.items()}
    assert Counter(strata.values()) == {"positive": 3, "negative": 3, "indeterminate": 3}
    groups = splits._stratified(strata, "validation-v3|")
    expected = {}
    for stratum, members in groups.items():
        independent = sorted((patient for patient, value in strata.items() if value == stratum),
                             key=lambda patient: (sha256(("validation-v3|" + patient).encode()).hexdigest(), patient))
        assert members == independent
        expected.update({patient: "validation_select" if rank % 2 == 0 else "validation_gate"
                         for rank, patient in enumerate(members)})
    result = project(records, contract, labels)
    assert result.complete
    assert result.validation_strata == tuple(sorted(strata.items()))
    assert result.validation_subroles == tuple(sorted(expected.items()))
    assert dict(result.validation_subroles) == splits.assign_validation_subroles(strata)
    assert Counter(dict(result.validation_subroles).values()) == {"validation_select": 6, "validation_gate": 3}
    for row in result.index:
        if row.patient in labels:
            assert row.split == "validation"
            assert f"padchest_gr/{row.patient}" in expected


def test_singletons_select_and_input_order_never_changes_registered_ranks(contract):
    labels = {"fixture-pos": [1], "fixture-neg": [0], "fixture-ind": [None]}
    records = [master(0)] + [master(i, study=f"study-{patient}", image=f"image-{patient}",
                                   patient=patient, split="fixture-validation")
                             for i, patient in enumerate(labels, 1)]
    first = project(records, contract, labels)
    second = project(records, contract, dict(reversed(list(labels.items()))))
    assert first.validation_strata == second.validation_strata
    assert first.validation_subroles == second.validation_subroles == tuple(
        sorted((f"padchest_gr/{patient}", "validation_select") for patient in labels))
    assert first.complete and second.complete


def test_all_eight_fixed_positive_rank_vectors_match_registered_policy(contract):
    labels = {f"p{i}": [1] for i in range(8)}
    records = [master(0)] + [master(i + 1, study=f"study-{patient}", image=f"image-{patient}",
                                       patient=patient, split="fixture-validation")
                             for i, patient in enumerate(labels)]
    assert dict(project(records, contract, labels).validation_subroles) == {
        "padchest_gr/p0": "validation_select", "padchest_gr/p1": "validation_select",
        "padchest_gr/p2": "validation_gate", "padchest_gr/p3": "validation_gate",
        "padchest_gr/p4": "validation_select", "padchest_gr/p5": "validation_gate",
        "padchest_gr/p6": "validation_select", "padchest_gr/p7": "validation_gate",
    }


def test_registered_hash_ties_use_exact_patient_id_and_keep_all_three_strata(
        contract, fixture_models, monkeypatch):
    records, _, labels = fixture_models
    salts = []

    def tied_key(salt, patient):
        salts.append(salt)
        return "0" * 64, patient

    monkeypatch.setattr(splits, "_key", tied_key)
    expected = {}
    for stratum in ("positive", "negative", "indeterminate"):
        members = sorted(f"padchest_gr/{patient}" for patient, values in labels.items()
                         if splits.patient_stratum(values) == stratum)
        expected.update({patient: "validation_select" if rank % 2 == 0 else "validation_gate"
                         for rank, patient in enumerate(members)})
    result = project(records, contract, labels)
    assert result.complete
    assert result.validation_subroles == tuple(sorted(expected.items()))
    assert salts and set(salts) == {"validation-v3|"}


def test_primary_released_e2l_and_exact_negative_whitelist_are_overlapping_units(contract):
    token = {"label": LABEL, "category": CATEGORY}
    annotations = [annotation(0, findings=[
        finding(assertion=False, evidence="released_e2l", sentence=SENTENCE, tokens=[token, token]),
        finding(assertion=False, evidence="released_e2l", sentence="INVENTED FIXTURE: unlisted sentence."),
        finding(assertion=False, evidence="reviewed", sentence=SENTENCE),
        finding(assertion=True, evidence="released_e2l", sentence=SENTENCE),
        finding(assertion=True, evidence="reviewed", sentence=SENTENCE),
    ])]
    result = decode(annotations, contract)
    assert result.complete
    assert_finding_units(result, annotations)
    assert result.primary_released_e2l_occurrences == ((0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 3, 0))
    assert result.whitelist_negative_occurrences == ((0, 0, 0), (0, 0, 1), (0, 2, 0))
    assert set(result.primary_released_e2l_occurrences) & set(result.whitelist_negative_occurrences) == {
        (0, 0, 0), (0, 0, 1)}
    assert result.token_count == 6
    assert all(row.disposition == CONFORMING for row in result.tokens)


@pytest.mark.parametrize("sentence", [SENTENCE + " ", SENTENCE.lower(), SENTENCE.replace(".", "!"), ""])
def test_negative_whitelist_sentence_is_exact_without_removing_primary_e2l(contract, sentence):
    result = decode([annotation(0, findings=[finding(assertion=False, evidence="released_e2l",
                                                   sentence=sentence)])], contract)
    assert result.primary_released_e2l_occurrences == ((0, 0, 0),)
    assert result.whitelist_negative_occurrences == ()


def test_whitelist_label_must_match_the_exact_sentence_label_pair(contract):
    result = decode([annotation(0, findings=[finding(assertion=False, evidence="released_e2l",
        sentence=SENTENCE, tokens=[{"label": "cardiomegaly", "category": "Cardiomegaly"}])])], contract)
    assert result.complete
    assert result.primary_released_e2l_occurrences == ((0, 0, 0),)
    assert result.whitelist_negative_occurrences == ()


class Trap:
    """Any attempt to inspect/consume a source-like object must escape the guard."""

    def touched(self, *args, **kwargs):
        raise AssertionError("FORBIDDEN_FIXTURE_INSPECTION")

    __iter__ = __len__ = __getitem__ = __bool__ = __str__ = __repr__ = touched
    __fspath__ = encode = items = keys = values = get = touched


class TextSubclass(str):
    pass


class ListSubclass(list):
    pass


class DictSubclass(dict):
    pass


@pytest.mark.parametrize("origin", [None, "production", "original", "synthetic", "generated_only",
                                     "synthetic_fixture ", 1, True, TextSubclass(ORIGIN)])
@pytest.mark.parametrize("entry", ["contract", "domains", "findings", "release"])
def test_origin_refuses_before_any_input_contract_reference_or_label_inspection(origin, entry):
    trap = Trap()
    if entry == "contract":
        call = partial(kernel.validate_contract, trap, expected_origin=origin,
                       table_a1=trap, memberships=trap, split_policy=trap)
    elif entry == "domains":
        call = partial(kernel.project_domains, trap, expected_origin=origin, contract=trap, validation_labels=trap)
    elif entry == "findings":
        call = partial(kernel.decode_generated_findings, trap, expected_origin=origin, contract=trap)
    else:
        call = partial(kernel.reconcile_candidate, trap, trap, expected_origin=origin,
                       contract=trap, validation_labels=trap)
    assert_refused(call, exact="KERNEL_ORIGIN_REFUSED")


@pytest.mark.parametrize("entry", ["domains", "findings", "release"])
def test_exact_origin_string_does_not_authorize_an_arbitrary_contract_object(entry):
    trap = Trap()
    if entry == "domains":
        call = partial(project, trap, trap, trap)
    elif entry == "findings":
        call = partial(decode, trap, trap)
    else:
        call = partial(reconcile, trap, trap, trap, trap)
    assert_refused(call)


def test_no_kernel_filesystem_network_process_dynamic_loading_logging_or_publication(
        document, references, fixture_models, monkeypatch, capsys):
    records, annotations, labels = fixture_models
    # All fixtures/public bytes and imports already exist before sentinel scope.
    attempts = []

    def forbidden(*args, **kwargs):
        attempts.append("FORBIDDEN_SIDE_EFFECT")
        raise AssertionError("FORBIDDEN_SIDE_EFFECT")

    with monkeypatch.context() as guard:
        for owner, names in (
            (builtins, ("open", "print", "eval", "exec")),
            (io, ("open",)),
            (Path, ("open", "read_bytes", "read_text", "write_bytes", "write_text", "mkdir", "unlink", "rename", "replace")),
            (os, ("open", "stat", "listdir", "scandir", "mkdir", "remove", "rename", "replace", "system")),
            (socket, ("socket", "create_connection")),
            (subprocess, ("Popen", "run", "call", "check_call", "check_output")),
            (importlib, ("import_module",)),
            (logging.Logger, ("_log",)),
        ):
            for name in names:
                guard.setattr(owner, name, forbidden)
        # Install last and undo first: pytest's own setattr helper imports
        # inspect. Only the four kernel calls are inside the import sentinel.
        guard.setattr(builtins, "__import__", forbidden)
        contract = bind(document, references)
        domains = project(records, contract, labels)
        findings = decode(annotations, contract)
        candidate = reconcile(records, annotations, contract, labels)
    assert attempts == []
    assert domains.complete and findings.complete and candidate.complete
    assert_held(candidate)
    captured = capsys.readouterr()
    assert captured.out == captured.err == ""


@pytest.mark.parametrize("reference", list(REFERENCE_PINS))
@pytest.mark.parametrize("mutation", ["same_size", "append", "oversize", "wrong_type"])
def test_reference_pins_refuse_before_table_or_json_parsing(
        document, references, reference, mutation, monkeypatch):
    changed = dict(references)
    raw = changed[reference]
    if mutation == "same_size":
        changed[reference] = bytes([raw[0] ^ 1]) + raw[1:]
    elif mutation == "append":
        changed[reference] = raw + b"\n"
    elif mutation == "oversize":
        changed[reference] = b"x" * (BOUNDS["MAX_REFERENCE_BYTES"] + 1)
    else:
        changed[reference] = bytearray(raw)

    def parser_trap(*args, **kwargs):
        raise AssertionError("REFERENCE_PARSED_BEFORE_PIN_CHECK")

    # The contract document is valid, so only reference/table parsing is trapped.
    monkeypatch.setattr(taxonomy_table, "parse_category_table", parser_trap)
    if hasattr(kernel, "parse_category_table"):
        monkeypatch.setattr(kernel, "parse_category_table", parser_trap)
    monkeypatch.setattr(json, "loads", parser_trap)
    assert_refused(lambda: bind(document, changed), exact=(
        "KERNEL_LIMIT_REFUSED" if mutation == "oversize" else "KERNEL_REFERENCE_REFUSED"))


@pytest.mark.parametrize("raw", [b"", b"{", b"null", b"[]", b"\xff", b'{"scope":NaN}',
                                b'{"scope":"generated_only","scope":"generated_only"}',
                                b'{"INVENTED_SECRET_CANARY":Infinity}'])
def test_raw_serializations_are_not_accepted_as_the_exact_document_mapping(references, raw):
    assert_refused(lambda: kernel.validate_contract(raw, expected_origin=ORIGIN, **references))


def test_document_byte_bound_precedes_inspecting_reference_traps(document):
    document["negative_whitelist"] = [{"sentence": "x" * 8192, "labels": [LABEL]}] * 9
    trap = Trap()
    assert len(encoded(document)) > BOUNDS["MAX_DOCUMENT_BYTES"]
    assert_refused(lambda: kernel.validate_contract(document, expected_origin=ORIGIN,
        table_a1=trap, memberships=trap, split_policy=trap), exact="KERNEL_LIMIT_REFUSED")


@pytest.mark.parametrize("mutation", ["deep", "wide", "nonfinite", "surrogate", "dict_subclass"])
def test_document_models_are_closed_and_bounded_before_normative_reference_inspection(document, mutation):
    if mutation == "deep":
        nested = None
        for _ in range(12):
            nested = [nested]
        document["heads"] = nested
    elif mutation == "wide":
        document["release_label_inventory"] = ["x"] * 257
    elif mutation == "nonfinite":
        document["release_inventory_complete"] = float("nan")
    elif mutation == "surrogate":
        document["negative_whitelist"][0]["sentence"] = "INVENTED_SECRET_CANARY\ud800"
    else:
        document = DictSubclass(document)
    trap = Trap()
    assert_refused(lambda: kernel.validate_contract(document, expected_origin=ORIGIN,
                   table_a1=trap, memberships=trap, split_policy=trap))


def test_large_valid_document_is_retained_without_truncating_whitelist_entries(document, references):
    document["negative_whitelist"] = [
        {"sentence": str(i) + "x" * 8191, "labels": [LABEL]} for i in range(6)]
    assert 48000 < len(encoded(document)) < BOUNDS["MAX_DOCUMENT_BYTES"]
    result = bind(document, references)
    assert not result.unresolved
    assert result.whitelist == tuple((row["sentence"], tuple(row["labels"]))
                                     for row in document["negative_whitelist"])


@pytest.mark.parametrize("field", ["schema", "scope", "identifier_domain", "split_mapping", "heads",
                                   "negative_whitelist", "normal_eligibility", "primary_policy", "sensitivity_policy"])
def test_missing_structural_fields_are_not_semantic_none(document, references, field):
    del document[field]
    assert_refused(lambda: bind(document, references))


@pytest.mark.parametrize("field,value", [
    ("INVENTED_SECRET_CANARY", "extra"), ("scope", "production"),
    ("schema", "cxr_audit.generated_release_contract/2"),
    ("primary_policy", "whitelist_only"), ("sensitivity_policy", "tiered_negatives_v3"),
    ("normal_eligibility", "NORMAL_FROM_EMPTY"), ("identifier_domain", "coerce_to_string"),
    ("assertion_encoding", "truthy"), ("evidence_encoding", "assumed_reviewed"),
    ("release_inventory_complete", 1), ("study_image_cardinality", "first_image"),
    ("join_cardinality", "choose_last"), ("release_label_inventory", [True]),
])
def test_unsupported_contract_grammar_and_policy_cannot_enable_a_route(document, references, field, value):
    document[field] = value
    assert_refused(lambda: bind(document, references))


@pytest.mark.parametrize("mutation", ["two", "four", "duplicate_source", "duplicate_target", "bad_target", "extra_field"])
def test_split_mapping_is_exactly_three_unique_explicit_pairs(document, references, mutation):
    mapping = document["split_mapping"]
    if mutation == "two":
        mapping.pop()
    elif mutation == "four":
        mapping.append({"source": "fixture-extra", "target": "train"})
    elif mutation == "duplicate_source":
        mapping[1]["source"] = mapping[0]["source"]
    elif mutation == "duplicate_target":
        mapping[1]["target"] = mapping[0]["target"]
    elif mutation == "bad_target":
        mapping[1]["target"] = "validation_select"
    else:
        mapping[1]["INVENTED_SECRET_CANARY"] = "extra"
    assert_refused(lambda: bind(document, references))


@pytest.mark.parametrize("slot", ["identifier_domain", "split_mapping", "study_image_cardinality", "join_cardinality",
                                  "assertion_encoding", "evidence_encoding", "release_label_inventory",
                                  "release_inventory_complete"])
def test_supported_none_contract_slots_remain_descriptive_and_withhold_whole_candidate(
        document, references, fixture_models, slot):
    document[slot] = None
    contract = bind(document, references)
    assert contract.unresolved
    records, annotations, labels = fixture_models
    result = reconcile(records, annotations, contract, labels)
    assert not result.complete
    assert result.status == "GENERATED_CANDIDATE_WITHHELD"
    assert result.withheld_reasons
    assert_domain_units(result.domains, len(records))
    assert_finding_units(result.findings, annotations)
    assert_held(result)


@pytest.mark.parametrize("mutation", ["incomplete", "unknown_inventory", "uncovered_selected", "category_subset",
                                    "category_conflict", "missing_category", "negative_alias", "core_negative"])
def test_inventory_and_normative_head_gaps_preserve_every_selected_head_and_withhold(
        document, references, fixture_models, mutation):
    if mutation == "incomplete":
        document["release_inventory_complete"] = False
    elif mutation == "unknown_inventory":
        document["release_label_inventory"].append("INVENTED_UNKNOWN_LABEL")
    elif mutation == "uncovered_selected":
        document["release_label_inventory"].remove(LABEL)
    elif mutation == "category_subset":
        document["heads"][2]["tokens"].pop()
    elif mutation == "category_conflict":
        document["heads"][1]["tokens"] = ["cardiomegaly"]
    elif mutation == "missing_category":
        document["heads"][1]["source_category"] = "INVENTED_UNKNOWN_CATEGORY"
    elif mutation == "negative_alias":
        document["heads"][1].update(source_category="Negative", tokens=["N/A"])
    else:
        document["heads"][0]["tokens"] = ["N/A"]
    contract = bind(document, references)
    assert contract.unresolved
    records, annotations, labels = fixture_models
    result = reconcile(records, annotations, contract, labels)
    assert result.selected_heads == tuple(head["id"] for head in document["heads"])
    assert tuple(head for head, _ in result.head_coverage) == result.selected_heads
    assert "UNRESOLVED" in dict(result.head_coverage).values()
    assert not result.complete and result.withheld_reasons
    assert_held(result)


@pytest.mark.parametrize("mutation", ["no_core", "two_core", "duplicate_id", "unsafe_id", "extra_head_field"])
def test_head_structure_refuses_without_silently_dropping_a_head(document, references, mutation):
    if mutation == "no_core":
        document["heads"].pop(0)
    elif mutation == "two_core":
        document["heads"].append({**document["heads"][0], "id": "second_fixture_core"})
    elif mutation == "duplicate_id":
        document["heads"][1]["id"] = document["heads"][0]["id"]
    elif mutation == "unsafe_id":
        document["heads"][0]["id"] = "../INVENTED_SECRET_CANARY"
    else:
        document["heads"][0]["INVENTED_SECRET_CANARY"] = "extra"
    assert_refused(lambda: bind(document, references))


def test_arbitrary_core_identifier_and_requested_head_order_are_preserved(document, references, fixture_models):
    document["heads"][0]["id"] = "fixture_other_core"
    document["heads"] = [document["heads"][2], document["heads"][0], document["heads"][1]]
    records, annotations, labels = fixture_models
    result = reconcile(records, annotations, bind(document, references), labels)
    assert result.complete
    assert result.selected_heads == ("fixture_heart", "fixture_other_core", "fixture_spine")


@pytest.mark.parametrize("field", ["study", "image", "patient", "split"])
def test_missing_and_none_fields_have_distinct_presence_relations_and_conserve_ordinals(contract, field):
    absent, explicit = master(0), master(1)
    del absent[field]
    explicit[field] = None
    result = project([absent, explicit], contract)
    assert_domain_units(result, 2)
    assert not result.complete and result.index == ()
    assert result.rows[0].fields == result.rows[1].fields
    offset = ("study", "image", "patient", "split").index(field)
    assert result.rows[0].present[offset] is False
    assert result.rows[1].present[offset] is True
    assert len(result.relations) == 2
    expected = "UNKNOWN_SPLIT" if field == "split" else "MISSING_IDENTIFIER"
    assert [row.disposition for row in result.rows] == [expected, expected]


@pytest.mark.parametrize("value", ["", " ", "\t\n"])
def test_empty_and_whitespace_identifiers_are_unresolved_not_normalized(contract, value):
    records = [master(0, patient=value)]
    result = project(records, contract)
    assert result.rows[0].fields[2] == value
    assert result.rows[0].disposition == "MISSING_IDENTIFIER"
    assert_domain_units(result, 1)
    assert not result.complete and result.index == ()


def test_case_padding_unicode_and_leading_zero_identity_spellings_stay_distinct(contract):
    identifiers = ["01", "1", "A", "a", " a ", "é", "e\u0301"]
    records = [master(i, study=f"study:{value}", image=f"image:{value}", patient=value)
               for i, value in enumerate(identifiers)]
    result = project(records, contract)
    assert result.complete
    assert [row.fields[2] for row in result.rows] == identifiers
    assert len(result.relations) == len(result.index) == len(identifiers)
    assert_domain_units(result, len(records))


@pytest.mark.parametrize("value", [0, 1, True, [], {}, TextSubclass("fixture-text")])
@pytest.mark.parametrize("field", ["study", "image", "patient", "split"])
def test_identity_types_are_exact_without_string_coercion(contract, field, value):
    row = master(0)
    row[field] = value
    assert_refused(lambda: project([row], contract))


@pytest.mark.parametrize("mutation", ["bool", "text", "negative", "gap", "duplicate", "reverse", "missing", "extra"])
def test_master_ordinals_are_exact_contiguous_ordered_and_fields_closed(contract, mutation):
    rows = [master(0), master(1)]
    if mutation == "bool":
        rows[0]["ordinal"] = False
    elif mutation == "text":
        rows[0]["ordinal"] = "0"
    elif mutation == "negative":
        rows[0]["ordinal"] = -1
    elif mutation == "gap":
        rows[1]["ordinal"] = 2
    elif mutation == "duplicate":
        rows[1]["ordinal"] = 0
    elif mutation == "reverse":
        rows.reverse()
    elif mutation == "missing":
        del rows[0]["ordinal"]
    else:
        rows[0]["INVENTED_SECRET_CANARY"] = "extra"
    assert_refused(lambda: project(rows, contract))


@pytest.mark.parametrize("value", [(), {}, Trap(), ListSubclass(), [DictSubclass(ordinal=0)]])
def test_master_container_types_are_closed_before_iteration(contract, value):
    assert_refused(lambda: project(value, contract))


def test_unknown_split_does_not_guess_a_source_role_from_other_rows_or_counts(contract):
    rows = [master(0), master(1, study="other-study", image="other-image",
                              patient="other-patient", split="train")]
    result = project(rows, contract)
    assert_domain_units(result, 2)
    assert [row.disposition for row in result.rows] == [CONFORMING, "UNKNOWN_SPLIT"]
    assert result.rows[1].canonical_split is None
    assert not result.complete and result.index == ()


@pytest.mark.parametrize("conflict", ["study_patient", "image_owner", "patient_partition", "study_image"])
def test_every_relation_conflict_participant_is_marked_without_first_last_selection(contract, conflict):
    if conflict == "study_patient":
        rows = [master(0), master(1, patient="other-patient")]
        code = "STUDY_PATIENT_CONFLICT"
    elif conflict == "image_owner":
        rows = [master(0), master(1, study="other-study", patient="other-patient")]
        code = "IMAGE_OWNER_CONFLICT"
    elif conflict == "patient_partition":
        rows = [master(0), master(1, study="other-study", image="other-image", split="fixture-test")]
        code = "PATIENT_PARTITION_CONFLICT"
    else:
        rows = [master(0), master(1, image="other-image")]
        code = "STUDY_IMAGE_CARDINALITY_CONFLICT"
    result = project(rows, contract)
    assert_domain_units(result, 2)
    assert dict(result.diagnostics)[code] > 0
    assert [row.disposition for row in result.rows] == ["RELATION_CONFLICT", "RELATION_CONFLICT"]
    assert not result.complete and result.index == ()


def test_overlapping_diagnostics_are_not_added_to_the_exclusive_master_partition(contract):
    result = project([master(0), master(1, patient="other-patient")], contract)
    diagnostics = dict(result.diagnostics)
    assert diagnostics["STUDY_PATIENT_CONFLICT"] > 0
    assert diagnostics["IMAGE_OWNER_CONFLICT"] > 0
    assert Counter(row.disposition for row in result.rows) == {"RELATION_CONFLICT": 2}
    assert_domain_units(result, 2)


def test_declared_one_to_many_preserves_images_but_withholds_legacy_index(document, references):
    document["study_image_cardinality"] = "one_to_many"
    result = project([master(0), master(1, image="other-image")], bind(document, references))
    assert_domain_units(result, 2)
    assert len(result.relations) == 2
    assert [row.disposition for row in result.rows] == [CONFORMING, CONFORMING]
    assert "STUDY_IMAGE_CARDINALITY_CONFLICT" not in dict(result.diagnostics)
    assert result.legacy_compatibility == "LEGACY_INDEX_CARDINALITY_UNSUPPORTED"
    assert result.index == () and not result.complete


def test_missing_train_has_its_own_legacy_disposition(contract):
    result = project([master(0, split="fixture-test")], contract)
    assert result.legacy_compatibility == "LEGACY_INDEX_NO_TRAIN"
    assert result.index == () and not result.complete
    assert_domain_units(result, 1)


def test_missing_validation_labels_withholds_instead_of_fabricating_indeterminate_strata(contract, fixture_models):
    records, _, _ = fixture_models
    result = project(records, contract)
    assert "STRATA_UNBOUND" in result.withheld_reasons
    assert result.validation_strata == result.validation_subroles == ()
    assert result.index == () and not result.complete
    assert_domain_units(result, len(records))


@pytest.mark.parametrize("mutation", ["missing_patient", "extra_patient", "train_patient", "test_patient",
                                    "empty", "bool", "float", "text", "tuple", "oversize", "dict_subclass"])
def test_validation_labels_bind_exact_patients_and_exact_observed_label_types(contract, fixture_models, mutation):
    records, _, labels = fixture_models
    patient = next(iter(labels))
    if mutation == "missing_patient":
        del labels[patient]
    elif mutation == "extra_patient":
        labels["INVENTED_SECRET_CANARY"] = [0]
    elif mutation == "train_patient":
        labels["fixture-patient"] = [1]
    elif mutation == "test_patient":
        labels["fixture-test-patient"] = [1]
    elif mutation == "empty":
        labels[patient] = []
    elif mutation == "bool":
        labels[patient] = [True]
    elif mutation == "float":
        labels[patient] = [1.0]
    elif mutation == "text":
        labels[patient] = ["1"]
    elif mutation == "tuple":
        labels[patient] = (1,)
    elif mutation == "oversize":
        labels[patient] = [0] * (BOUNDS["MAX_STRATA_LABELS"] + 1)
    else:
        labels = DictSubclass(labels)
    if mutation in {"missing_patient", "extra_patient", "train_patient", "test_patient"}:
        result = project(records, contract, labels)
        assert "STRATA_UNBOUND" in result.withheld_reasons
        assert result.validation_strata == result.validation_subroles == ()
        assert not result.complete and result.index == ()
        assert_domain_units(result, len(records))
    else:
        assert_refused(lambda: project(records, contract, labels))


def test_all_32_labels_are_consumed_without_truncating_a_final_positive(contract):
    rows = [master(0), master(1, study="val-study", image="val-image", patient="val-patient",
                              split="fixture-validation")]
    result = project(rows, contract, {"val-patient": [0] * 31 + [1]})
    assert result.complete
    assert result.validation_strata == (("padchest_gr/val-patient", "positive"),)


@pytest.mark.parametrize("location", ["annotation", "finding", "token"])
def test_annotation_finding_and_token_fields_are_closed(contract, location):
    item = annotation(0)
    target = item if location == "annotation" else item["findings"][0]
    if location == "token":
        target = target["tokens"][0]
    target["INVENTED_SECRET_CANARY"] = "extra"
    assert_refused(lambda: decode([item], contract))


@pytest.mark.parametrize("field,value", [("ordinal", True), ("ordinal", "0"), ("ordinal", 1),
    ("study", 1), ("image", False), ("findings_complete", 1), ("normal_syntax", "false"),
    ("findings", ()), ("findings", [Trap()])])
def test_annotation_structure_rejects_coercion_and_bad_ordinals(contract, field, value):
    item = annotation(0)
    item[field] = value
    assert_refused(lambda: decode([item], contract))


@pytest.mark.parametrize("field", ["ordinal", "findings"])
def test_annotation_required_fields_are_not_silently_supplied(contract, field):
    item = annotation(0)
    del item[field]
    assert_refused(lambda: decode([item], contract))


@pytest.mark.parametrize("field,value", [("assertion", 1), ("assertion", "False"),
    ("evidence", 1), ("sentence", False), ("tokens", ()), ("tokens", [Trap()])])
def test_finding_structure_rejects_truthiness_and_container_coercion(contract, field, value):
    item = finding()
    item[field] = value
    assert_refused(lambda: decode([annotation(0, findings=[item])], contract))


@pytest.mark.parametrize("field,value", [("label", 1), ("label", True), ("category", []),
                                       ("category", TextSubclass(CATEGORY))])
def test_token_identity_types_are_exact(contract, field, value):
    item = finding()
    item["tokens"][0][field] = value
    assert_refused(lambda: decode([annotation(0, findings=[item])], contract))


@pytest.mark.parametrize("field,value", [("assertion", None), ("evidence", None), ("evidence", "INVENTED_UNKNOWN_EVIDENCE")])
def test_unknown_assertion_or_evidence_retains_every_occurrence_with_specific_disposition(contract, field, value):
    item = finding(assertion=False, evidence="released_e2l", sentence=SENTENCE)
    item[field] = value
    annotations = [annotation(0, findings=[item])]
    result = decode(annotations, contract)
    assert_finding_units(result, annotations)
    assert result.tokens[0].disposition == "UNBOUND_ASSERTION_OR_EVIDENCE"
    assert result.findings[0].disposition == "FINDING_UNRESOLVED"
    assert result.annotations[0].disposition == "ANNOTATION_UNRESOLVED"
    assert result.primary_released_e2l_occurrences == result.whitelist_negative_occurrences == ()
    assert not result.complete and result.withheld_reasons


@pytest.mark.parametrize("label,category,disposition", [
    (LABEL, None, "UNBOUND_CATEGORY"), ("INVENTED_UNKNOWN_LABEL", CATEGORY, "UNCOVERED_TOKEN"),
    (LABEL.upper(), CATEGORY, "UNCOVERED_TOKEN"), ("N/A", "Negative", "UNCOVERED_TOKEN"),
    (LABEL, "Cardiomegaly", "CATEGORY_CONFLICT"),
])
def test_taxonomy_token_gaps_and_conflicts_are_retained_without_normal_aliases(contract, label, category, disposition):
    annotations = [annotation(0, findings=[finding(tokens=[{"label": label, "category": category}])])]
    result = decode(annotations, contract)
    assert_finding_units(result, annotations)
    assert (result.tokens[0].label, result.tokens[0].category) == (label, category)
    assert result.tokens[0].disposition == disposition
    assert not result.complete and result.withheld_reasons


@pytest.mark.parametrize("complete", [False, None])
def test_unbound_annotation_inventory_cannot_become_complete(contract, complete):
    item = annotation(0)
    item["findings_complete"] = complete
    result = decode([item], contract)
    assert result.annotations[0].disposition == "ANNOTATION_UNRESOLVED"
    assert not result.complete and result.withheld_reasons


@pytest.mark.parametrize("location,field,disposition", [
    ("finding", "assertion", "UNBOUND_ASSERTION_OR_EVIDENCE"),
    ("finding", "evidence", "UNBOUND_ASSERTION_OR_EVIDENCE"),
    ("token", "label", "UNCOVERED_TOKEN"),
    ("token", "category", "UNBOUND_CATEGORY"),
])
def test_missing_meaning_is_retained_without_filling_semantic_defaults(contract, location, field, disposition):
    item = finding()
    target = item if location == "finding" else item["tokens"][0]
    del target[field]
    annotations = [annotation(0, findings=[item])]
    result = decode(annotations, contract)
    assert_finding_units(result, annotations)
    assert result.tokens[0].disposition == disposition
    assert not result.complete


@pytest.mark.parametrize("findings", [[], [finding(tokens=[])]])
def test_normal_syntax_and_empty_findings_never_infer_absent_labels_or_normal(contract, findings):
    item = annotation(0, findings=findings)
    item["normal_syntax"] = True
    decoded = decode([item], contract)
    result = reconcile([master(0)], [item], contract)
    assert_finding_units(decoded, [item])
    assert decoded.token_count == 0
    assert decoded.primary_released_e2l_occurrences == decoded.whitelist_negative_occurrences == ()
    assert not decoded.complete and not result.complete
    assert decoded.annotations[0].disposition == "ANNOTATION_UNRESOLVED"
    assert result.normal_route == "UNBOUND_NO_SYNTAX_INFERENCE"
    assert_held(result)


def test_normal_syntax_does_not_erase_explicit_positive_or_negative_tokens(contract):
    item = annotation(0, findings=[finding(), finding(assertion=False, evidence="released_e2l", sentence=SENTENCE)])
    item["normal_syntax"] = True
    result = decode([item], contract)
    assert result.token_count == 2
    assert [row.assertion for row in result.findings] == [True, False]
    assert [row.label for row in result.tokens] == [LABEL, LABEL]
    assert result.primary_released_e2l_occurrences == result.whitelist_negative_occurrences == ((0, 1, 0),)


def test_repeated_master_annotation_finding_and_token_occurrences_have_separate_conservation_equations(
        document, references):
    document["join_cardinality"] = "many_master_to_many_annotation"
    contract = bind(document, references)
    token = {"label": LABEL, "category": CATEGORY}
    repeated = finding(assertion=False, evidence="released_e2l", sentence=SENTENCE, tokens=[token, token])
    records = [master(i) for i in range(3)]
    annotations = [annotation(i, findings=[copy.deepcopy(repeated), copy.deepcopy(repeated)]) for i in range(2)]
    result = reconcile(records, annotations, contract)
    assert result.complete
    assert_domain_units(result.domains, 3)
    assert len(result.domains.relations) == 1 and result.domains.relations[0].ordinals == (0, 1, 2)
    assert_finding_units(result.findings, annotations)
    assert result.findings.annotation_count == 2
    assert result.findings.finding_count == 4
    assert result.findings.token_count == 8
    assert len(result.findings.primary_released_e2l_occurrences) == 8
    assert len(result.findings.whitelist_negative_occurrences) == 8
    assert result.join_edges == tuple((m, a) for m in range(3) for a in range(2))
    assert len(result.master_join) == 3 and len(result.annotation_join) == 2


def test_default_join_marks_all_duplicate_annotation_objects_ambiguous(contract):
    records, annotations = [master(0), master(1)], [annotation(0), annotation(1)]
    result = reconcile(records, annotations, contract)
    assert not result.complete
    assert result.master_join == ((0, "AMBIGUOUS"), (1, "AMBIGUOUS"))
    assert result.annotation_join == ((0, "AMBIGUOUS"), (1, "AMBIGUOUS"))
    assert_finding_units(result.findings, annotations)
    assert_domain_units(result.domains, 2)
    assert_held(result)


def test_orphan_masters_and_annotations_are_retained_with_no_link(contract):
    records = [master(0), master(1, study="orphan-master", image="orphan-master-image", patient="orphan-patient")]
    annotations = [annotation(0), annotation(1, study="orphan-annotation", image="orphan-annotation-image")]
    result = reconcile(records, annotations, contract)
    assert result.join_edges == ((0, 0),)
    assert dict(result.master_join)[1] == dict(result.annotation_join)[1] == "NO_LINK"
    assert_domain_units(result.domains, 2)
    assert_finding_units(result.findings, annotations)
    assert not result.complete and result.withheld_reasons


def test_missing_join_identity_stays_unbound_instead_of_linking_none_to_none(contract):
    record, item = master(0), annotation(0)
    del record["image"]
    del item["image"]
    result = reconcile([record], [item], contract)
    assert result.join_edges == ()
    assert result.master_join == result.annotation_join == ((0, "UNBOUND_JOIN"),)
    assert not result.complete


def test_semantically_unbound_join_contract_retains_every_unit_as_unbound(document, references):
    document["join_cardinality"] = None
    result = reconcile([master(0)], [annotation(0)], bind(document, references))
    assert result.join_edges == ()
    assert result.master_join == result.annotation_join == ((0, "UNBOUND_JOIN"),)
    assert not result.complete
    assert_held(result)


def test_same_count_changed_raw_models_are_recomputed_instead_of_trusting_a_summary(contract, fixture_models):
    records, annotations, labels = fixture_models
    good = reconcile(records, annotations, contract, labels)
    altered = copy.deepcopy(annotations)
    altered[0]["image"] = "INVENTED_SUBSTITUTED_IMAGE"
    changed = reconcile(records, altered, contract, labels)
    assert good.complete and not changed.complete
    assert good.findings.annotation_count == changed.findings.annotation_count
    assert good.findings.finding_count == changed.findings.finding_count
    assert good.findings.token_count == changed.findings.token_count
    assert dict(changed.master_join)[0] == dict(changed.master_join)[1] == "NO_LINK"
    assert dict(changed.annotation_join)[0] == "NO_LINK"
    assert changed.join_edges != good.join_edges
    altered[0]["image"] = annotations[0]["image"]
    altered[0]["findings"][0]["tokens"][0]["label"] = "INVENTED_SUBSTITUTED_LABEL"
    changed_tokens = reconcile(records, altered, contract, labels)
    assert changed_tokens.findings.token_count == good.findings.token_count
    assert changed_tokens.findings.tokens[0].disposition == "UNCOVERED_TOKEN"
    assert not changed_tokens.complete


def test_precomputed_components_are_not_accepted_as_raw_models(contract, fixture_models):
    records, annotations, labels = fixture_models
    domains, findings = project(records, contract, labels), decode(annotations, contract)
    assert_refused(lambda: reconcile(domains, annotations, contract, labels))
    assert_refused(lambda: reconcile(records, findings, contract, labels))


@pytest.mark.parametrize("kind", ["master", "annotation", "findings", "tokens_per_finding", "tokens_total"])
def test_aggregate_and_container_limits_refuse_without_truncating(contract, kind):
    if kind == "master":
        assert_refused(lambda: project([Trap()] * (BOUNDS["MAX_MASTER"] + 1), contract), exact="KERNEL_LIMIT_REFUSED")
    elif kind == "annotation":
        assert_refused(lambda: decode([Trap()] * (BOUNDS["MAX_ANNOTATIONS"] + 1), contract), exact="KERNEL_LIMIT_REFUSED")
    elif kind == "findings":
        items = [annotation(0, findings=[finding(tokens=[])] * (BOUNDS["MAX_FINDINGS"] + 1))]
        assert_refused(lambda: decode(items, contract), exact="KERNEL_LIMIT_REFUSED")
    elif kind == "tokens_per_finding":
        items = [annotation(0, findings=[finding(tokens=[Trap()] * (BOUNDS["MAX_TOKENS_PER_FINDING"] + 1))])]
        assert_refused(lambda: decode(items, contract), exact="KERNEL_LIMIT_REFUSED")
    else:
        token = {"label": LABEL, "category": CATEGORY}
        full = finding(tokens=[token] * BOUNDS["MAX_TOKENS_PER_FINDING"])
        # Each finding is legal, but the aggregate is exactly one too large.
        items = [annotation(0, findings=[full] * 256 + [finding()])]
        assert_refused(lambda: decode(items, contract), exact="KERNEL_LIMIT_REFUSED")


def test_findings_limit_is_an_aggregate_across_annotation_objects(contract):
    empty = finding(tokens=[])
    annotations = [annotation(0, findings=[empty] * 8192),
                   annotation(1, findings=[empty] * 8192),
                   annotation(2, findings=[empty])]
    assert_refused(lambda: decode(annotations, contract), exact="KERNEL_LIMIT_REFUSED")


def test_fixed_engineering_bounds_are_not_caller_configurable_release_facts():
    for name, value in BOUNDS.items():
        assert getattr(kernel, name) == value


def test_repeated_sentence_bytes_hit_aggregate_retention_bound_before_output(contract):
    sentence = "x" * kernel.MAX_SENTENCE_BYTES
    one = annotation(0, findings=[finding(sentence=sentence)])
    assert decode([one], contract).complete
    count = kernel.MAX_INPUT_TEXT_BYTES // kernel.MAX_SENTENCE_BYTES + 1
    many = [annotation(i, findings=[finding(sentence=sentence)]) for i in range(count)]
    assert len(many) <= kernel.MAX_ANNOTATIONS
    assert_refused(lambda: decode(many, contract), exact="KERNEL_LIMIT_REFUSED")


@pytest.mark.parametrize("kind", ["heads", "inventory"])
def test_contract_collection_bounds_precede_bad_member_inspection(document, references, kind):
    # Closed JSON containers can carry invalid scalar members, not Python traps.
    key, bound = ("heads", "MAX_HEADS") if kind == "heads" else ("release_label_inventory", "MAX_INVENTORY")
    document[key] = [None] * (BOUNDS[bound] + 1)
    assert_refused(lambda: bind(document, references))


@pytest.mark.parametrize("kind", ["identifier", "label", "category", "sentence"])
def test_utf8_byte_limits_are_checked_without_character_count_or_normalization(contract, kind):
    if kind == "identifier":
        value = "é" * (BOUNDS["MAX_IDENTIFIER_BYTES"] // 2 + 1)
        assert_refused(lambda: project([master(0, patient=value)], contract))
    elif kind == "sentence":
        value = "é" * (BOUNDS["MAX_SENTENCE_BYTES"] // 2 + 1)
        assert_refused(lambda: decode([annotation(0, findings=[finding(sentence=value)])], contract))
    else:
        token = {"label": LABEL, "category": CATEGORY}
        token[kind] = "é" * (BOUNDS["MAX_TOKEN_BYTES"] // 2 + 1)
        assert_refused(lambda: decode([annotation(0, findings=[finding(tokens=[token])])], contract))


def test_exact_identifier_sentence_and_per_finding_bounds_retain_last_occurrence(contract):
    patient = "é" * (BOUNDS["MAX_IDENTIFIER_BYTES"] // 2)
    result = project([master(0, patient=patient)], contract)
    assert result.complete and result.rows[0].fields[2] == patient
    sentence = "é" * (BOUNDS["MAX_SENTENCE_BYTES"] // 2)
    token = {"label": LABEL, "category": CATEGORY}
    annotations = [annotation(0, findings=[finding(sentence=sentence,
                            tokens=[token] * BOUNDS["MAX_TOKENS_PER_FINDING"])])]
    decoded = decode(annotations, contract)
    assert decoded.complete
    assert decoded.findings[0].sentence == sentence
    assert decoded.tokens[-1].token_ordinal == 255
    assert_finding_units(decoded, annotations)


def test_master_bound_accepts_all_4096_duplicate_occurrences_and_keeps_one_relation(contract):
    records = [master(i) for i in range(BOUNDS["MAX_MASTER"])]
    result = project(records, contract)
    assert result.complete
    assert_domain_units(result, 4096)
    assert len(result.relations) == 1 and result.relations[0].ordinals == tuple(range(4096))


def test_token_aggregate_bound_accepts_all_65536_occurrences_without_deduplication(contract):
    token = {"label": LABEL, "category": CATEGORY}
    block = finding(tokens=[token] * 256)
    annotations = [annotation(i, study=f"fixture-study-{i}", image=f"fixture-image-{i}",
                              findings=[block] * 16) for i in range(16)]
    result = decode(annotations, contract)
    assert result.complete and result.token_count == 65536
    assert_finding_units(result, annotations)
    assert (result.tokens[-1].annotation_ordinal, result.tokens[-1].finding_ordinal,
            result.tokens[-1].token_ordinal) == (15, 15, 255)


def test_many_to_many_edge_product_bound_is_separate_from_object_counts(document, references):
    document["join_cardinality"] = "many_master_to_many_annotation"
    contract = bind(document, references)
    annotations = [annotation(i) for i in range(256)]
    records = [master(i) for i in range(256)]
    result = reconcile(records, annotations, contract)
    assert result.complete
    assert len(result.join_edges) == 65536
    assert result.join_edges[0] == (0, 0) and result.join_edges[-1] == (255, 255)
    assert result.domains.record_count == result.findings.annotation_count == 256
    assert len(result.master_join) == len(result.annotation_join) == 256
    assert_refused(lambda: reconcile(records + [master(256)], annotations, contract), exact="KERNEL_LIMIT_REFUSED")


@pytest.mark.parametrize("kind", ["master", "annotation", "sentence", "token"])
def test_lone_surrogates_are_typed_privacy_safe_refusals(contract, kind):
    value = "INVENTED_SECRET_CANARY\ud800"
    if kind == "master":
        call = partial(project, [master(0, patient=value)], contract)
    elif kind == "annotation":
        call = partial(decode, [annotation(0, study=value)], contract)
    elif kind == "sentence":
        call = partial(decode, [annotation(0, findings=[finding(sentence=value)])], contract)
    else:
        call = partial(decode, [annotation(0, findings=[finding(
            tokens=[{"label": value, "category": CATEGORY}])])], contract)
    assert_refused(call)


def immutable_tree(value):
    if is_dataclass(value) and not isinstance(value, type):
        assert value.__dataclass_params__.frozen
        for field in fields(value):
            immutable_tree(getattr(value, field.name))
    elif type(value) is tuple:
        for member in value:
            immutable_tree(member)
    else:
        assert type(value) in {str, bytes, int, bool, type(None)}


def test_outputs_are_deeply_immutable_and_detached_from_all_mutable_inputs(
        contract, document, references, fixture_models):
    references = dict(references)
    records, annotations, labels = fixture_models
    before = copy.deepcopy((records, annotations, labels, document, references))
    result = reconcile(records, annotations, contract, labels)
    assert (records, annotations, labels, document, references) == before
    immutable_tree(contract)
    immutable_tree(result)
    with pytest.raises(FrozenInstanceError):
        result.complete = False
    with pytest.raises(FrozenInstanceError):
        result.domains.rows[0].disposition = "changed"
    with pytest.raises(TypeError):
        result.join_edges[0] = (999, 999)
    records[0]["patient"] = "INVENTED_MUTATED_PATIENT"
    annotations[0]["findings"][0]["tokens"][0]["label"] = "INVENTED_MUTATED_LABEL"
    labels[next(iter(labels))][:] = [None]
    document["heads"][0]["tokens"].clear()
    references["table_a1"] = b"INVENTED_CHANGED_REFERENCE"
    assert result.domains.rows[0].fields[2] == "fixture-patient"
    assert result.findings.tokens[0].label == LABEL
    assert result.complete


def test_caller_written_convenience_fields_never_replace_revalidated_contract_content(
        document, references, fixture_models):
    document["release_inventory_complete"] = False
    actual = bind(document, references)
    assert actual.unresolved
    forged = replace(actual, unresolved=(), heads=(), binding="0" * 64)
    records, annotations, labels = fixture_models
    result = reconcile(records, annotations, forged, labels)
    assert not result.complete and result.withheld_reasons
    assert result.selected_heads == tuple(head["id"] for head in document["heads"])
    assert result.domains.contract_binding == result.findings.contract_binding == actual.binding
    assert_held(result)


@pytest.mark.parametrize("raw", [b"{", b"null", b"[]", b"\xff", b'{"scope":NaN}',
    b'{"scope":"generated_only","scope":"generated_only"}'])
def test_forged_retained_document_bytes_undergo_strict_revalidation(contract, raw):
    forged = replace(contract, document=raw)
    assert_refused(lambda: project([master(0)], forged))


@pytest.mark.parametrize("consume", [
    lambda forged: project([master(0)], forged),
    lambda forged: decode([annotation(0)], forged),
    lambda forged: reconcile([master(0)], [annotation(0)], forged),
], ids=["project", "decode", "reconcile"])
@pytest.mark.parametrize("raw", [
    b"[" * 65536,
    b"[" * 2048 + b"0" + b"]" * 2048,
    b'{"a":' * 10000,
    b'{"a":' * 2048 + b"0" + b"}" * 2048,
], ids=["open-arrays", "closed-arrays", "open-objects", "closed-objects"])
def test_forged_retained_deep_json_refuses_before_parser(contract, consume, raw, monkeypatch):
    assert len(raw) <= kernel.MAX_DOCUMENT_BYTES

    def forbidden_parser(*_args, **_kwargs):
        pytest.fail("deep retained bytes reached the JSON parser")

    monkeypatch.setattr(kernel.json, "loads", forbidden_parser)
    assert_refused(lambda: consume(replace(contract, document=raw)), exact="KERNEL_LIMIT_REFUSED")


@pytest.mark.parametrize("depth", [8, 9])
def test_retained_json_container_depth_boundary_is_checked_before_parser(contract, depth, monkeypatch):
    loads = kernel.json.loads
    calls = []

    def observed_parser(*args, **kwargs):
        calls.append(True)
        return loads(*args, **kwargs)

    monkeypatch.setattr(kernel.json, "loads", observed_parser)
    raw = b"[" * depth + b"0" + b"]" * depth
    code = "KERNEL_FIELDS_REFUSED" if depth == 8 else "KERNEL_LIMIT_REFUSED"
    assert_refused(lambda: project([master(0)], replace(contract, document=raw)), exact=code)
    assert len(calls) == (1 if depth == 8 else 0)


def test_retained_json_depth_scan_ignores_brackets_and_escaped_quotes_inside_strings(document, references):
    document["negative_whitelist"][0]["sentence"] = '[' * 64 + '{"a":"quote \\" slash \\\\ } ]"}' + ']' * 64
    contract = bind(document, references)
    assert project([master(0)], contract).complete


@pytest.mark.parametrize("consume", [
    lambda forged: project([master(0)], forged),
    lambda forged: decode([annotation(0)], forged),
    lambda forged: reconcile([master(0)], [annotation(0)], forged),
], ids=["project", "decode", "reconcile"])
def test_json_parser_recursion_error_maps_to_fixed_limit_refusal(contract, consume, monkeypatch):
    def recursive_parser(*_args, **_kwargs):
        raise RecursionError("INVENTED_SECRET_CANARY")

    monkeypatch.setattr(kernel.json, "loads", recursive_parser)
    assert_refused(lambda: consume(contract), exact="KERNEL_LIMIT_REFUSED")


@pytest.mark.parametrize("reference", list(REFERENCE_PINS))
def test_forged_contract_reference_bytes_are_rechecked_without_authority_from_its_class_or_hash(
        contract, reference):
    forged = replace(contract, **{reference: b"INVENTED_SECRET_CANARY"})
    assert_refused(lambda: decode([annotation(0)], forged), exact="KERNEL_REFERENCE_REFUSED")


def test_data_reprs_are_redacted_and_no_receipt_hmac_w_path_or_public_serializer_exists(contract, fixture_models):
    records, annotations, labels = fixture_models
    annotations[0]["findings"][0]["sentence"] = "INVENTED_SECRET_CANARY: never print this sentence."
    result = reconcile(records, annotations, contract, labels)
    objects = [contract, *contract.heads, result, result.domains, result.findings,
               *result.domains.rows, *result.domains.relations, *result.domains.index,
               *result.findings.annotations, *result.findings.findings, *result.findings.tokens]
    for value in objects:
        shown = repr(value)
        assert "INVENTED_SECRET_CANARY" not in shown
        assert "fixture-study" not in shown and "fixture-image" not in shown and "fixture-patient" not in shown
        assert SENTENCE not in shown and LABEL not in shown
    for name in ("hmac", "HMAC", "W", "path", "receipt", "caller_capability", "acceptance_capability",
                 "publish", "write", "to_json", "to_public", "public_serializer", "authorize"):
        assert not hasattr(result, name)
    assert_held(result)


@pytest.mark.parametrize("extra", ["out", "path", "callback", "decoder", "limits", "capability", "hmac", "W"])
def test_public_entry_points_expose_no_publication_plugins_or_caller_authority(contract, extra):
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        kernel.reconcile_candidate([master(0)], [annotation(0)], expected_origin=ORIGIN,
                                   contract=contract, **{extra: Trap()})
