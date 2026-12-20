"""PI2338 codec A synthetic controls: AUTHORED_NOT_RUN, no runtime claim."""

from __future__ import annotations

import json

import pytest

from cxr_audit.eval import public_json as pj

PARSE = "PUBLIC_RULEBOOK_PARSE"
LARGE = "PUBLIC_RULEBOOK_TOO_LARGE"
DEEP = "PUBLIC_RULEBOOK_TOO_DEEP"
MARK = "PRIVATE_JSON_VALUE_MUST_NOT_APPEAR"


def refused(raw, code, source="synthetic public JSON"):
    with pytest.raises(pj.PublicJsonError) as caught:
        pj.parse_public_json(raw, source)
    assert caught.value.code == code
    assert str(caught.value) == f"{code}: public JSON refused"
    return caught.value


def test_contract_constants_are_exact():
    assert pj.PUBLIC_MAX_BYTES == 1048576
    assert pj.PUBLIC_MAX_DEPTH == 10


@pytest.mark.parametrize("raw, value, kind", (
    (b"null", None, type(None)), (b"true", True, bool), (b"false", False, bool),
    (b"1", 1, int), (b"1.0", 1.0, float), (b"3.5e-1", 0.35, float),
    (b'"text"', "text", str), (b"[]", [], list), (b"{}", {}, dict),
))
def test_scalar_and_root_shapes_remain_parsed_values(raw, value, kind):
    result = pj.parse_public_json(raw, "synthetic scalar")
    assert type(result) is kind
    assert result == value


def test_unicode_whitespace_key_order_and_finite_exponents_are_not_canonicalized():
    raw = ' { "z": 3.5e-1, "a": "Ж😀" } \r\n'.encode()
    result = pj.parse_public_json(raw, "synthetic spelling")
    assert list(result) == ["z", "a"]
    assert result == {"z": 0.35, "a": "Ж😀"}
    assert type(result["z"]) is float


@pytest.mark.parametrize("kind", ("array", "object", "mixed"))
def test_depth_ten_is_allowed(kind):
    if kind == "array":
        raw = b"[" * 10 + b"0" + b"]" * 10
    elif kind == "object":
        raw = b'{"x":' * 10 + b"0" + b"}" * 10
    else:
        raw = b'{"x":' + b"[" * 9 + b"0" + b"]" * 9 + b"}"
    result = pj.parse_public_json(raw, "synthetic depth ten")
    for _ in range(10):
        result = result["x"] if type(result) is dict else result[0]
    assert result == 0


@pytest.mark.parametrize("raw", (
    b"[" * 11 + b"0" + b"]" * 11,
    b'{"x":' * 11 + b"0" + b"}" * 11,
    b'{"x":' + b"[" * 10 + b"0" + b"]" * 10 + b"}",
))
def test_depth_eleven_is_refused_before_the_decoder(monkeypatch, raw):
    calls = []

    def no_decoder(*args):
        calls.append(args)
        raise AssertionError("decoder reached after excessive nesting")

    monkeypatch.setattr(pj, "_strict_json", no_decoder)
    refused(raw, DEEP)
    assert calls == []


def test_exact_size_is_allowed_and_excess_is_refused_before_decoder(monkeypatch):
    calls = []

    def decoder(raw, source):
        calls.append((raw, source))

    monkeypatch.setattr(pj, "_strict_json", decoder)
    raw = b"null" + b" " * (1048576 - 4)
    assert pj.parse_public_json(raw, "size boundary") is None
    assert len(calls) == 1 and calls[0][0] is raw
    refused(raw + b" ", LARGE)
    assert len(calls) == 1


def test_real_strict_port_accepts_whitespace_at_exact_size():
    raw = b"null" + b" " * (1048576 - 4)
    assert pj.parse_public_json(raw, "synthetic exact size") is None


@pytest.mark.parametrize("slashes", range(6))
def test_string_braces_and_escape_parity_do_not_count_as_nesting(slashes):
    text = "\\" * slashes + '"' + "[{" * 20 + "}]" * 20
    raw = json.dumps({"text": text, "after": [0]}).encode("utf-8")
    assert pj.parse_public_json(raw, "synthetic escape parity") == {"text": text, "after": [0]}


@pytest.mark.parametrize("raw", (
    b"", b" ", b"{", b"[}", b"]", b"{} {}", b"[1,]", b"01", b"1e",
    b'"unterminated', b'"bad\\q"', b'"line\nbreak"', b"\xff",
    b'"\xc3\x28"', b"\xef\xbb\xbf{}", b'{"x":1,"x":2}',
    b'{"outer":[{"x":1,"x":2}]}', b'{"x":1,"\\u0078":2}',
    b"NaN", b"Infinity", b"-Infinity", b"1e10000", b"-1e10000",
    b'{"x":[1e10000]}',
))
def test_supplied_strict_semantics_refuse_bad_json(raw):
    refused(raw, PARSE)


@pytest.mark.parametrize("raw", (None, True, 1, "null", bytearray(b"null"), memoryview(b"null")))
def test_input_is_exact_bytes_without_coercion(monkeypatch, raw):
    def no_decoder(*args):
        raise AssertionError("non-bytes input reached decoder")

    monkeypatch.setattr(pj, "_strict_json", no_decoder)
    refused(raw, PARSE)


def test_bytes_subclass_is_not_coerced():
    class BytesSubclass(bytes):
        pass

    refused(BytesSubclass(b"null"), PARSE)


def test_late_port_uses_the_existing_expected_scope_strict_json(monkeypatch):
    from cxr_audit.eval import expected_scope as es

    calls = []
    sentinel = object()

    def decoder(raw, source):
        calls.append((raw, source))
        return sentinel

    monkeypatch.setattr(es, "strict_json", decoder)
    raw, source = b"null", "trusted caller label"
    assert pj.parse_public_json(raw, source) is sentinel
    assert calls == [(raw, source)]


def test_declared_scope_error_is_opaque_and_suppressed(monkeypatch):
    from cxr_audit.eval import expected_scope as es

    def decoder(*args):
        raise es.ScopeError(MARK)

    monkeypatch.setattr(es, "strict_json", decoder)
    error = refused(b"null", PARSE, MARK * 100)
    assert MARK not in str(error)
    assert len(str(error)) < 100
    assert error.__cause__ is None
    assert error.__suppress_context__ is True


def test_duplicate_key_and_raw_values_are_not_in_outer_refusal():
    raw = ('{"' + MARK + '":"' + MARK + '","' + MARK + '":2}').encode("utf-8")
    error = refused(raw, PARSE, MARK)
    assert MARK not in str(error)


def test_recursion_error_is_a_depth_refusal(monkeypatch):
    def decoder(*args):
        raise RecursionError(MARK)

    monkeypatch.setattr(pj, "_strict_json", decoder)
    error = refused(b"null", DEEP)
    assert error.__suppress_context__ is True


@pytest.mark.parametrize("failure", (ValueError, TypeError, RuntimeError, SystemExit, KeyboardInterrupt))
def test_unrelated_failures_are_not_relabelled_as_parse_success_or_refusal(monkeypatch, failure):
    from cxr_audit.eval import expected_scope as es

    def decoder(*args):
        raise failure(MARK)

    monkeypatch.setattr(es, "strict_json", decoder)
    with pytest.raises(failure, match=MARK):
        pj.parse_public_json(b"null", "synthetic unrelated failure")


def test_error_codes_are_fixed_and_read_only():
    error = pj.PublicJsonError(PARSE)
    assert isinstance(error, ValueError)
    with pytest.raises(AttributeError):
        error.code = MARK
    with pytest.raises(ValueError, match="unknown public JSON refusal code"):
        pj.PublicJsonError(MARK)


def _raw_escape_boundary(pairs, parity, inner_depth):
    slashes = bytes((92,)) * (2 * pairs + (parity == "odd"))
    if parity == "even":
        prefix = b'["' + slashes + b'",'
        text = "\\" * pairs
    else:
        prefix = b'["' + slashes + b'"[{",'
        text = "\\" * pairs + '"[{'
    raw = prefix + b"[" * inner_depth + b"0" + b"]" * inner_depth + b"]"
    return raw, text


@pytest.mark.parametrize("pairs", range(4))
@pytest.mark.parametrize("parity", ("even", "odd"))
def test_raw_escape_parity_cannot_hide_depth_eleven(monkeypatch, pairs, parity):
    raw, _ = _raw_escape_boundary(pairs, parity, 10)
    calls = []

    def no_decoder(*args):
        calls.append(args)
        raise AssertionError("escape undercount allowed excessive nesting into decoder")

    monkeypatch.setattr(pj, "_strict_json", no_decoder)
    refused(raw, DEEP)
    assert calls == []


@pytest.mark.parametrize("pairs", range(4))
@pytest.mark.parametrize("parity", ("even", "odd"))
def test_raw_escape_parity_depth_ten_through_real_port(pairs, parity):
    raw, text = _raw_escape_boundary(pairs, parity, 9)
    result = pj.parse_public_json(raw, "synthetic raw escape boundary")
    assert result[0] == text
    inner = result[1]
    for _ in range(9):
        inner = inner[0]
    assert inner == 0
