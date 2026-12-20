"""PI2338 helper C private-key second-screen controls: AUTHORED_NOT_RUN."""

from __future__ import annotations

import math
from collections.abc import Mapping
from copy import deepcopy
from decimal import Decimal

import pytest

from cxr_audit.eval import public_key_screen as screen

FIELD = "PUBLIC_RULEBOOK_FIELD_TYPE"
DEEP = "PUBLIC_RULEBOOK_TOO_DEEP"
MARK = "ARBITRARY_INPUT_MUST_NOT_BE_REFLECTED"
LITERALS = (
    "decided_ids_sha256", "anchor_ids_sha256", "semantic_support_inputs",
    "certification", "metadata", "sample_id", "sample_ids",
)
REGEX_KEYS = (
    "id_sha256", "ids_sha256", "x_id_sha256", "x_ids_sha256", "_id_sha256",
    "ordered_sha256", "ordered_anysha256", "ordered__sha256",
)


def refused(doc, code):
    with pytest.raises(screen.PublicKeyScreenError) as caught:
        screen.has_private_public_keys(doc)
    assert caught.value.code == code
    assert str(caught.value) == f"{code}: public key screen refused"
    assert MARK not in str(caught.value)
    return caught.value


def located(key, where):
    if where == "top":
        return {key: None}
    if where == "dict":
        return {"clean": {"branch": {key: None}}}
    return [{"clean": [0, {key: None}]}]


@pytest.mark.parametrize("key", LITERALS)
@pytest.mark.parametrize("where", ("top", "dict", "list"))
def test_every_exact_literal_at_every_requested_location(key, where):
    assert screen.has_private_public_keys(located(key, where)) is True


@pytest.mark.parametrize("key", REGEX_KEYS)
@pytest.mark.parametrize("where", ("top", "dict", "list"))
def test_both_raw_regex_routes_at_top_and_nested_locations(key, where):
    assert screen.has_private_public_keys(located(key, where)) is True


@pytest.mark.parametrize("key, expected", (
    ("id_sha256\n", True), ("ids_sha256\n", True),
    ("prefix_ids_sha256\n", True), ("ordered_sha256\n", True),
    ("ordered_xsha256\n", True), ("prefix\n_ids_sha256", True),
    ("id_sha256\n\n", False), ("ordered_sha256\n\n", False),
    ("ordered_a\nsha256", False), ("ordered_\nsha256", False),
    ("id_sha256\r\n", False), ("ordered_sha256\r\n", False),
    ("prefixordered_xsha256", False), ("xids_sha256", False),
    ("identity_sha256", False), ("idss_sha256", False),
    ("id_sha256_suffix", False), ("metadata\n", False),
))
def test_python_search_default_dot_and_dollar_semantics_are_preserved(key, expected):
    assert screen.has_private_public_keys({key: None}) is expected


@pytest.mark.parametrize("key", (
    "", "clean", "Metadata", "CERTIFICATION", "SAMPLE_ID", "Sample_ids",
    "DECIDED_IDS_SHA256", "ID_sha256", "id_SHA256", "Ordered_sha256",
    "user_metadata", "certificationish", "sample_ids_extra", "metadata ",
    " metadata", "orderedish_xsha256", "ids_sha256x", "ıd_sha256",
))
def test_benign_case_and_whitespace_variants_are_not_normalized(key):
    assert screen.has_private_public_keys({key: None}) is False


def test_keys_in_siblings_after_clean_branches_are_found():
    doc = {"first": {"clean": [None, False, 1]}, "second": [{"metadata": None}]}
    assert screen.has_private_public_keys(doc) is True
    assert screen.has_private_public_keys([{}, [], {"later": [{"id_sha256": 0}]}]) is True


def test_private_looking_values_alone_do_not_match():
    values = list(LITERALS) + list(REGEX_KEYS)
    doc = {"clean": values, "branch": [{"other": "metadata"}]}
    assert screen.has_private_public_keys(doc) is False
    for value in values:
        assert screen.has_private_public_keys(value) is False


@pytest.mark.parametrize("doc", (None, True, False, 0, 1, 1.0, -0.0, "text", [], {}))
def test_json_scalar_roots_and_clean_containers_return_plain_false(doc):
    result = screen.has_private_public_keys(doc)
    assert type(result) is bool
    assert result is False


def test_positive_boolean_returns_no_offending_key_or_pointer():
    result = screen.has_private_public_keys({"metadata": MARK})
    assert type(result) is bool
    assert result is True


@pytest.mark.parametrize("bad", (
    b"value", bytearray(b"value"), memoryview(b"value"), (1, 2), {1, 2},
    frozenset((1, 2)), Decimal(1), complex(1, 2), object(),
))
def test_unsupported_types_are_refused_without_coercion(bad):
    refused(bad, FIELD)
    refused({"clean": [bad]}, FIELD)


@pytest.mark.parametrize("bad", (math.nan, math.inf, -math.inf))
def test_nonfinite_floats_are_refused_even_after_a_match(bad):
    refused(bad, FIELD)
    refused({"metadata": None, "later": [bad]}, FIELD)


@pytest.mark.parametrize("key", (None, True, 1, 1.0, b"key", ("key",)))
def test_only_exact_string_keys_are_allowed(key):
    refused({key: None}, FIELD)
    refused({"metadata": None, "later": {key: None}}, FIELD)


def test_native_subclasses_are_not_silently_accepted():
    class StringSubclass(str):
        pass

    class IntSubclass(int):
        pass

    class FloatSubclass(float):
        pass

    class ListSubclass(list):
        pass

    class DictSubclass(dict):
        pass

    for value in (StringSubclass("metadata"), IntSubclass(1), FloatSubclass(1),
                  ListSubclass(), DictSubclass()):
        refused(value, FIELD)
    refused({StringSubclass("metadata"): None}, FIELD)


def test_custom_mapping_and_value_hooks_are_never_invoked():
    calls = []

    class MappingTrap(Mapping):
        def __iter__(self):
            calls.append("iter")
            raise AssertionError("custom iteration")

        def __len__(self):
            calls.append("len")
            raise AssertionError("custom length")

        def __getitem__(self, key):
            calls.append("getitem")
            raise AssertionError("custom access")

        def __repr__(self):
            calls.append("repr")
            raise AssertionError("input reflection")

        def __str__(self):
            calls.append("str")
            raise AssertionError("input coercion")

    refused(MappingTrap(), FIELD)
    refused({"metadata": MappingTrap()}, FIELD)
    assert calls == []


@pytest.mark.parametrize("kind", ("list", "dict", "mutual"))
def test_cycles_refuse_and_preserve_original_links(kind):
    if kind == "list":
        doc = []
        doc.append(doc)
        refused(doc, FIELD)
        assert len(doc) == 1 and doc[0] is doc
    elif kind == "dict":
        doc = {"metadata": None}
        doc["self"] = doc
        refused(doc, FIELD)
        assert list(doc) == ["metadata", "self"] and doc["self"] is doc
    else:
        doc = []
        child = {"back": doc}
        doc.append(child)
        refused(doc, FIELD)
        assert doc[0] is child and child["back"] is doc


@pytest.mark.parametrize("private", (False, True))
@pytest.mark.parametrize("kind", ("list", "dict", "mixed"))
def test_aggregate_depth_ten_allowed_and_eleven_refused(private, kind):
    doc = {"metadata" if private else "clean": None}
    for index in range(9):
        doc = {"branch": doc} if kind == "dict" or (kind == "mixed" and index % 2) else [doc]
    assert screen.has_private_public_keys(doc) is private
    refused([doc], DEEP)


def test_matching_first_branch_does_not_hide_invalid_later_tree():
    refused([{"metadata": None}, object()], FIELD)
    refused({"metadata": None, "later": object()}, FIELD)
    deep = []
    for _ in range(10):
        deep = [deep]
    refused({"metadata": None, "later": deep}, DEEP)


@pytest.mark.parametrize("private", (False, True))
def test_shared_acyclic_references_and_caller_objects_are_preserved(private):
    shared = {"metadata" if private else "clean": [None, True, 1, 1.0, "sample_ids"]}
    doc = {"first": shared, "second": [shared]}
    before = deepcopy(doc)
    assert screen.has_private_public_keys(doc) is private
    assert doc == before
    assert doc["first"] is shared and doc["second"][0] is shared


def test_refusal_does_not_echo_arbitrary_keys_or_values_or_mutate_input():
    bad = object()
    doc = {MARK: bad}
    error = refused(doc, FIELD)
    assert len(str(error)) < 100
    assert list(doc) == [MARK] and doc[MARK] is bad


def test_depth_and_error_code_contract_is_fixed():
    assert screen.PUBLIC_MAX_DEPTH == 10
    error = screen.PublicKeyScreenError(FIELD)
    assert isinstance(error, ValueError)
    with pytest.raises(AttributeError):
        error.code = MARK
    with pytest.raises(ValueError, match="unknown public key screen refusal code"):
        screen.PublicKeyScreenError(MARK)
