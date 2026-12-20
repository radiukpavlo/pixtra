"""PI2338 codec B synthetic controls: AUTHORED_NOT_RUN, no runtime claim."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from copy import deepcopy
from decimal import Decimal

import pytest

from cxr_audit.eval import public_json as pj
from cxr_audit.eval import public_json_canonical as canonical

FIELD = "PUBLIC_RULEBOOK_FIELD_TYPE"
DEEP = "PUBLIC_RULEBOOK_TOO_DEEP"
LARGE = "PUBLIC_RULEBOOK_TOO_LARGE"
MARK = "ARBITRARY_PROJECTION_VALUE"


def refused(doc, code):
    with pytest.raises(pj.PublicJsonError) as caught:
        canonical.public_json_bytes(doc)
    assert caught.value.code == code
    assert str(caught.value) == f"{code}: public JSON refused"
    return caught.value


def test_exact_canonical_vector_has_sorted_keys_indent_ascii_and_one_final_lf():
    doc = {"z": [True, 1, 1.0, None, 0.35], "a": "Ж😀"}
    expected = (
        b'{\n  "a": "\\u0416\\ud83d\\ude00",\n  "z": [\n'
        b'    true,\n    1,\n    1.0,\n    null,\n    0.35\n  ]\n}\n'
    )
    result = canonical.public_json_bytes(doc)
    assert type(result) is bytes
    assert result == expected
    assert not result.endswith(b"\n\n")


@pytest.mark.parametrize("doc, expected", (
    (None, b"null\n"), (True, b"true\n"), (False, b"false\n"),
    (1, b"1\n"), (1.0, b"1.0\n"), (-0.0, b"-0.0\n"),
    ("text", b'"text"\n'), ({}, b"{}\n"), ([], b"[]\n"),
))
def test_root_scalars_and_empty_native_containers_preserve_exact_types(doc, expected):
    assert canonical.public_json_bytes(doc) == expected


def test_one_one_point_zero_and_true_have_distinct_bytes():
    outputs = tuple(canonical.public_json_bytes(value) for value in (1, 1.0, True))
    assert outputs == (b"1\n", b"1.0\n", b"true\n")
    assert len(set(outputs)) == 3


def test_dict_insertion_order_is_irrelevant_but_list_order_is_preserved():
    first = {"z": {"b": 2, "a": 1}, "a": [2, 1]}
    second = {"a": [2, 1], "z": {"a": 1, "b": 2}}
    assert canonical.public_json_bytes(first) == canonical.public_json_bytes(second)
    assert canonical.public_json_bytes([2, 1]) == b"[\n  2,\n  1\n]\n"
    assert canonical.public_json_bytes([2, 1]) != canonical.public_json_bytes([1, 2])


def test_finite_noncanonical_exponent_is_encoded_as_its_float_value():
    value = pj.parse_public_json(b"3.5e-1", "synthetic encoder input")
    assert type(value) is float
    assert canonical.public_json_bytes(value) == b"0.35\n"


def test_quotes_controls_and_unicode_are_escaped_without_value_repair():
    value = '"\\\n\tЖ'
    encoded = canonical.public_json_bytes(value)
    assert encoded == b'"\\"\\\\\\n\\t\\u0416"\n'
    assert json.loads(encoded) == value


@pytest.mark.parametrize("bad", (math.nan, math.inf, -math.inf))
@pytest.mark.parametrize("container", ("root", "list", "dict"))
def test_nonfinite_scalars_are_field_type_refusals(bad, container):
    doc = bad if container == "root" else [bad] if container == "list" else {"x": bad}
    refused(doc, FIELD)


@pytest.mark.parametrize("bad", (
    b"value", bytearray(b"value"), memoryview(b"value"), (1, 2), {1, 2},
    frozenset((1, 2)), Decimal("0.35"), complex(1, 2), object(),
))
def test_non_json_types_are_not_coerced(bad):
    refused(bad, FIELD)
    refused({"nested": [bad]}, FIELD)


@pytest.mark.parametrize("key", (None, True, 1, 1.0, b"key", ("key",)))
def test_non_string_keys_are_refused_instead_of_json_key_coercion(key):
    refused({key: "value"}, FIELD)


def test_native_subclasses_are_refused():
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

    for value in (StringSubclass("x"), IntSubclass(1), FloatSubclass(1.0),
                  ListSubclass([1]), DictSubclass(x=1)):
        refused(value, FIELD)
    refused({StringSubclass("x"): 1}, FIELD)


def test_custom_mapping_hooks_are_never_invoked():
    calls = []

    class MappingTrap(Mapping):
        def __iter__(self):
            calls.append("iter")
            raise AssertionError("custom mapping iteration")

        def __len__(self):
            calls.append("len")
            raise AssertionError("custom mapping length")

        def __getitem__(self, key):
            calls.append("getitem")
            raise AssertionError("custom mapping access")

    refused(MappingTrap(), FIELD)
    assert calls == []


@pytest.mark.parametrize("kind", ("self_list", "self_dict", "mutual"))
def test_cycles_refuse_without_mutation(kind):
    if kind == "self_list":
        doc = []
        doc.append(doc)
        refused(doc, FIELD)
        assert len(doc) == 1 and doc[0] is doc
    elif kind == "self_dict":
        doc = {}
        doc["self"] = doc
        refused(doc, FIELD)
        assert list(doc) == ["self"] and doc["self"] is doc
    else:
        doc = []
        child = {"back": doc}
        doc.append(child)
        refused(doc, FIELD)
        assert doc[0] is child and child["back"] is doc


def test_shared_acyclic_containers_are_allowed_and_caller_objects_are_unchanged():
    shared = {"x": [1, 1.0, True, "Ж"]}
    doc = [shared, shared]
    before = deepcopy(doc)
    result = canonical.public_json_bytes(doc)
    assert json.loads(result) == before
    assert doc == before
    assert doc[0] is shared and doc[1] is shared


@pytest.mark.parametrize("kind", ("list", "dict", "mixed"))
def test_container_depth_ten_is_allowed_and_eleven_is_refused(kind):
    doc = 0
    for index in range(10):
        doc = {"x": doc} if kind == "dict" or (kind == "mixed" and index % 2) else [doc]
    result = canonical.public_json_bytes(doc)
    assert json.loads(result) == doc
    refused([doc], DEEP)


def test_size_includes_ascii_encoding_and_the_final_lf():
    doc = "x" * (1048576 - 3)
    result = canonical.public_json_bytes(doc)
    assert len(result) == 1048576
    assert result == b'"' + b"x" * (1048576 - 3) + b'"\n'
    refused(doc + "x", LARGE)
    # UTF-8 input text would fit, but ensure_ascii expands each Ж to six bytes.
    refused("Ж" * 200000, LARGE)


def test_encoder_does_not_reparse_its_own_output(monkeypatch):
    def no_parse(*args, **kwargs):
        raise AssertionError("encoder must not reparse its own output")

    monkeypatch.setattr(pj, "parse_public_json", no_parse)
    assert canonical.public_json_bytes({"x": 1}) == b'{\n  "x": 1\n}\n'


def test_encoding_options_are_the_declared_standard_json_contract(monkeypatch):
    calls = []

    def dumps(doc, **kwargs):
        calls.append((doc, kwargs))
        return "null"

    monkeypatch.setattr(canonical.json, "dumps", dumps)
    assert canonical.public_json_bytes(None) == b"null\n"
    assert calls == [(None, {"indent": 2, "sort_keys": True, "ensure_ascii": True, "allow_nan": False})]


@pytest.mark.parametrize("failure", (TypeError, ValueError, OverflowError))
def test_declared_encoding_failures_are_bounded_field_refusals(monkeypatch, failure):
    def dumps(*args, **kwargs):
        raise failure(MARK)

    monkeypatch.setattr(canonical.json, "dumps", dumps)
    error = refused({"x": 1}, FIELD)
    assert MARK not in str(error)
    assert error.__suppress_context__ is True


def test_encoder_recursion_error_is_a_depth_refusal(monkeypatch):
    def dumps(*args, **kwargs):
        raise RecursionError(MARK)

    monkeypatch.setattr(canonical.json, "dumps", dumps)
    refused(None, DEEP)


@pytest.mark.parametrize("failure", (RuntimeError, MemoryError, SystemExit, KeyboardInterrupt))
def test_unrelated_encoder_failures_propagate(monkeypatch, failure):
    def dumps(*args, **kwargs):
        raise failure(MARK)

    monkeypatch.setattr(canonical.json, "dumps", dumps)
    with pytest.raises(failure, match=MARK):
        canonical.public_json_bytes(None)
