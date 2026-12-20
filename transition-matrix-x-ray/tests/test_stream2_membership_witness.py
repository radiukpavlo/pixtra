"""F-1 increment 0, revision 1: the shared label-free membership witness W (wire, limits and strict codec).

Contract: N4 revision 2 review, the integrator's shared-interface FINAL of 22 October 2026 and the I1 nested-wire
disposition of 23 October 2026. Generated synthetic fixtures only; no file, pixel, label, canvas or real membership
is read, and nothing here grants a read.
"""
from __future__ import annotations

import ast
import copy
import dataclasses
import hashlib
import json
import sys
import types
from pathlib import Path

import pytest

from cxr_audit.provenance import membership_witness as mw

KEYS = ("padchest_gr/SYNTHETIC_0002.png", "padchest_gr/SYNTHETIC_0000.png", "padchest_gr/SYNTHETIC_0001.png")
ACCENTED = "padchest_gr/SYNTHETIC_" + chr(0xE9) + ".png"           # one non-ASCII code point, kept as exact bytes
LONE_SURROGATE = "padchest_gr/SYNTHETIC_" + chr(0xD800) + ".png"   # not encodable as UTF-8


def _doc(keys=KEYS):
    return {
        "schema": mw.WITNESS_SCHEMA, "mode": "synthetic_fixture", "scope": dict(mw.SCOPE),
        "source_release_identity": {"dataset": "padchest_gr", "release_id": "synthetic-release"},
        "s01_split_assignment": {"assignment_identity": "synthetic-split", "sha256": "a" * 64, "bytes": 10},
        "recipe_config_identities": {"preprocessing_sha256": "b" * 64, "adapter_sha256": "c" * 64,
                                     "cohort_config_sha256": "d" * 64, "split_config_sha256": "e" * 64},
        "source_owner_provenance": {"capture_identity": "synthetic-provenance", "sha256": "f" * 64, "bytes": 3,
                                    "attribution": mw.SYNTHETIC_ATTRIBUTION},
        "member_identity_domain": mw.MEMBER_IDENTITY_DOMAIN,
        "member_count": len(keys),
        "members": [{"ordinal": i, "source_member_key": key} for i, key in enumerate(keys)],
    }


def _unchecked(doc, **dumps):
    """Serialize without validation, so that parse_witness itself must refuse."""
    options = {"sort_keys": True, "ensure_ascii": False, "separators": (",", ":")} | dumps
    return (json.dumps(doc, **options) + "\n").encode("utf-8", "surrogatepass")


def test_the_interface_literals_are_the_reviewed_values():
    assert mw.WITNESS_SCHEMA == "cxr_audit.source_owner_membership_witness/1"
    assert mw.MEMBER_IDENTITY_DOMAIN == "cxr_audit.s01.meta.sample_id/padchest_gr"
    assert mw.MEMBER_KEY_PREFIX == "padchest_gr/" and mw.WITNESS_MODES == ("synthetic_fixture",)
    assert mw.SCOPE == {"dataset": "padchest_gr", "partition": "validation_select", "purpose": "membership_only"}
    assert mw.SYNTHETIC_ATTRIBUTION == "synthetic_source_owner_attribution_only"
    assert len(mw.FIELDS) == 10 and mw.FIELDS == {
        "schema", "mode", "scope", "source_release_identity", "s01_split_assignment", "recipe_config_identities",
        "source_owner_provenance", "member_identity_domain", "member_count", "members"}
    assert mw.RECIPE_CONFIG_FIELDS == {"preprocessing_sha256", "adapter_sha256", "cohort_config_sha256",
                                       "split_config_sha256"}
    assert dataclasses.asdict(mw.WITNESS_LIMITS) == {
        "max_members": 65_536, "max_witness_bytes": 64 * 2**20, "max_descriptor_bytes": 2**20,
        "max_metadata_input_bytes": 256 * 2**20, "max_total_input_bytes": 512 * 2**20,
        "max_member_key_bytes": 512, "max_identity_bytes": 128, "max_provenance_refs": 64, "max_json_depth": 16}
    with pytest.raises(dataclasses.FrozenInstanceError):
        mw.WITNESS_LIMITS.max_members = 1


def test_the_round_trip_keeps_the_split_order_and_binds_the_exact_bytes():
    raw = mw.canonical_witness_bytes(_doc())
    witness = mw.parse_witness(raw)
    assert witness.member_keys == KEYS                                  # authoritative order, not sorted
    assert witness.sha256 == mw.witness_sha256(raw) == hashlib.sha256(raw).hexdigest()
    assert witness.mode == "synthetic_fixture" and mw.canonical_witness_bytes(witness.document) == raw
    assert witness.document == _doc()
    assert raw.endswith(b"}\n") and raw.count(b"\n") == 1 and b"\r" not in raw


def _set(path, value):
    def mutate(doc):
        *parents, last = path
        target = doc
        for key in parents:
            target = target[key]
        target[last] = value
    return mutate


def _drop(*path):
    def mutate(doc):
        *parents, last = path
        target = doc
        for key in parents:
            target = target[key]
        target.pop(last)
    return mutate


def _rename(parent, old, new):
    def mutate(doc):
        doc[parent][new] = doc[parent].pop(old)
    return mutate


def _member_key(value):
    return _set(("members", 0, "source_member_key"), value)


# The increment-0 shapes that the I1 disposition replaced must now refuse.
E80700F_SHAPES = {
    "old_release_key": _rename("source_release_identity", "release_id", "release"),
    "old_split_schema": _set(("s01_split_assignment", "schema"), "cxr_audit.synthetic_split_capture/1"),
    "old_split_domain": _set(("s01_split_assignment", "member_identity_domain"), mw.MEMBER_IDENTITY_DOMAIN),
    "old_config_list": _set(("recipe_config_identities",),
                            [{"name": "configs/cohorts.yaml", "sha256": "b" * 64, "bytes": 1}]),
    "old_provenance_list": _set(("source_owner_provenance",),
                                [{"role": "split_capture", "ref": "synthetic", "sha256": "d" * 64, "bytes": 3}]),
}

MUTATIONS = {
    **E80700F_SHAPES,
    "unknown_field": _set(("readiness",), "accepted"),
    "removed_s02_ledger_field": _set(("s02_ledger",), {"sha256": "e" * 64}),
    "removed_canvas_digest_field": _set(("members", 0, "canvas_sha256"), "e" * 64),
    "removed_source_file_digest_field": _set(("members", 0, "source_file_sha256"), "e" * 64),
    "missing_field": _drop("scope"),
    "other_schema": _set(("schema",), "cxr_audit.source_owner_membership_witness/2"),
    "production_mode": _set(("mode",), "production"),
    "train_scope": _set(("scope", "partition"), "train"),
    "scope_extra_key": _set(("scope", "labels"), "excluded"),
    "scope_as_string": _set(("scope",), "padchest_gr/validation_select"),
    "other_release_dataset": _set(("source_release_identity", "dataset"), "mimic"),
    "release_id_missing": _drop("source_release_identity", "release_id"),
    "release_extra_key": _set(("source_release_identity", "url"), "synthetic"),
    "release_id_not_text": _set(("source_release_identity", "release_id"), 5),
    "split_identity_missing": _drop("s01_split_assignment", "assignment_identity"),
    "split_extra_key": _set(("s01_split_assignment", "path"), "synthetic"),
    "config_missing": _drop("recipe_config_identities", "adapter_sha256"),
    "config_extra": _set(("recipe_config_identities", "detector_sha256"), "a" * 64),
    "config_uppercase_hex": _set(("recipe_config_identities", "adapter_sha256"), "B" * 64),
    "config_not_text": _set(("recipe_config_identities", "split_config_sha256"), 7),
    "provenance_attribution_missing": _drop("source_owner_provenance", "attribution"),
    "provenance_other_attribution": _set(("source_owner_provenance", "attribution"), "source_owner_attested"),
    "provenance_signature_field": _set(("source_owner_provenance", "signature"), "synthetic"),
    "provenance_identity_missing": _drop("source_owner_provenance", "capture_identity"),
    "domain_alias": _set(("member_identity_domain",), "padchest_gr.sample_id"),
    "count_bool": _set(("member_count",), True),
    "count_float": _set(("member_count",), 3.0),
    "count_mismatch": _set(("member_count",), 2),
    "ordinal_from_one": _set(("members", 0, "ordinal"), 1),
    "ordinal_bool": _set(("members", 0, "ordinal"), False),
    "ordinals_swapped": lambda doc: doc["members"].reverse(),
    "member_extra_field": _set(("members", 0, "label"), 1),
    "repeated_key": _member_key(KEYS[1]),
    "key_without_prefix": _member_key("SYNTHETIC_0002.png"),
    "key_prefix_only": _member_key("padchest_gr/"),
    "key_other_cohort": _member_key("mimic/SYNTHETIC_0002.png"),
    "key_newline": _member_key("padchest_gr/SYNTHETIC\n0002.png"),
    "key_nul": _member_key("padchest_gr/SYNTHETIC\x000002.png"),
    "key_tab": _member_key("padchest_gr/SYNTHETIC\t0002.png"),
    "key_del": _member_key("padchest_gr/SYNTHETIC\x7f0002.png"),
    "key_lone_surrogate": _member_key(LONE_SURROGATE),
    "key_too_long": _member_key("padchest_gr/" + "x" * 501),
    "key_not_text": _member_key(7),
    "short_hex": _set(("s01_split_assignment", "sha256"), "a" * 63),
    "uppercase_split_hex": _set(("s01_split_assignment", "sha256"), "A" * 64),
    "zero_bytes": _set(("s01_split_assignment", "bytes"), 0),
    "negative_bytes": _set(("source_owner_provenance", "bytes"), -3),
    "bool_bytes": _set(("source_owner_provenance", "bytes"), True),
    "float_bytes": _set(("source_owner_provenance", "bytes"), 3.0),
    "bytes_over_metadata_bound": _set(("s01_split_assignment", "bytes"), 256 * 2**20 + 1),
    "identity_control_character": _set(("source_release_identity", "release_id"), "synthetic\nrelease"),
    "identity_del": _set(("source_owner_provenance", "capture_identity"), "synthetic\x7f"),
    "identity_too_long": _set(("s01_split_assignment", "assignment_identity"), "x" * 129),
    "identity_empty": _set(("source_owner_provenance", "capture_identity"), ""),
    "identity_lone_surrogate": _set(("source_release_identity", "release_id"), "synthetic" + chr(0xD800)),
}


@pytest.mark.parametrize("name", sorted(MUTATIONS))
def test_every_contract_violation_refuses_in_both_directions(name):
    doc = _doc()
    MUTATIONS[name](doc)
    with pytest.raises(mw.WitnessError):
        mw.canonical_witness_bytes(copy.deepcopy(doc))
    with pytest.raises(mw.WitnessError):
        mw.parse_witness(_unchecked(doc))


def _with_key(key):
    doc = _doc()
    doc["members"][0]["source_member_key"] = key
    return doc


RAW = {
    "pretty_printed": lambda raw: _unchecked(_doc(), indent=1, separators=(",", ": ")),
    "unsorted_keys": lambda raw: _unchecked(_doc(), sort_keys=False),
    "ascii_escaped": lambda raw: _unchecked(_with_key(ACCENTED), ensure_ascii=True),
    "no_trailing_lf": lambda raw: raw[:-1],
    "crlf": lambda raw: raw[:-1] + b"\r\n",
    "two_trailing_lf": lambda raw: raw + b"\n",
    "leading_space": lambda raw: b" " + raw,
    "byte_order_mark": lambda raw: b"\xef\xbb\xbf" + raw,
    "invalid_utf8": lambda raw: raw[:-2] + b"\xff}\n",
    "repeated_json_key": lambda raw: raw.replace(b"{", b'{"mode":"synthetic_fixture",', 1),
    "float_number": lambda raw: raw.replace(b'"bytes":10', b'"bytes":10.0', 1),
    "nan_constant": lambda raw: raw.replace(b'"bytes":10', b'"bytes":NaN', 1),
    "integer_past_digit_limit": lambda raw: raw.replace(b'"bytes":10', b'"bytes":1' + b"0" * 5000, 1),
    "not_an_object": lambda raw: b"[]\n",
    "deep_nesting": lambda raw: b"[" * 100_000 + b"]" * 100_000 + b"\n",
}


@pytest.mark.parametrize("name", sorted(RAW))
def test_non_canonical_or_non_strict_bytes_refuse(name):
    raw = mw.canonical_witness_bytes(_doc())
    altered = RAW[name](raw)
    assert altered != raw
    with pytest.raises(mw.WitnessError):
        mw.parse_witness(altered)


def test_an_integer_past_the_decoder_digit_limit_is_a_typed_refusal():
    limit = sys.get_int_max_str_digits()
    assert limit > 0, "this interpreter has no integer-string digit limit"
    raw = mw.canonical_witness_bytes(_doc())
    altered = raw.replace(b'"bytes":10', b'"bytes":1' + b"0" * limit, 1)
    assert altered != raw
    with pytest.raises(mw.WitnessError, match="cannot convert") as caught:
        mw.parse_witness(altered)
    assert type(caught.value) is mw.WitnessError and caught.value.__cause__ is None


def test_a_utf8_key_is_kept_as_exact_bytes():
    raw = mw.canonical_witness_bytes(_with_key(ACCENTED))
    assert ACCENTED.encode("utf-8") in raw and mw.parse_witness(raw).member_keys[0] == ACCENTED


def test_text_input_is_refused():
    with pytest.raises(mw.WitnessError):
        mw.parse_witness(mw.canonical_witness_bytes(_doc()).decode("utf-8"))
    with pytest.raises(mw.WitnessError):
        mw.witness_sha256("not bytes")


class _Decoded(BaseException):
    """Escapes any ``except Exception``: reaching the decoder at all fails the test."""


def test_the_byte_bound_refuses_before_any_decoding(monkeypatch):
    raw = mw.canonical_witness_bytes(_doc())

    def decoder_reached(*_args, **_kwargs):
        raise _Decoded

    monkeypatch.setattr(mw, "json", types.SimpleNamespace(loads=decoder_reached, dumps=json.dumps,
                                                          JSONDecodeError=json.JSONDecodeError))
    monkeypatch.setattr(mw, "WITNESS_LIMITS", dataclasses.replace(mw.WITNESS_LIMITS, max_witness_bytes=len(raw) - 1))
    with pytest.raises(mw.WitnessError, match="byte bound"):
        mw.parse_witness(raw)
    monkeypatch.setattr(mw, "WITNESS_LIMITS", dataclasses.replace(mw.WITNESS_LIMITS, max_witness_bytes=len(raw)))
    with pytest.raises(_Decoded):                                         # positive control: at the bound it decodes
        mw.parse_witness(raw)


def test_member_count_depth_and_key_bounds_with_positive_controls(monkeypatch):
    mw.parse_witness(mw.canonical_witness_bytes(_with_key("padchest_gr/" + "x" * 500)))     # 512 bytes: accepted
    raw = mw.canonical_witness_bytes(_doc())
    monkeypatch.setattr(mw, "WITNESS_LIMITS", dataclasses.replace(mw.WITNESS_LIMITS, max_members=len(KEYS) - 1))
    with pytest.raises(mw.WitnessError, match="member_count"):
        mw.parse_witness(raw)
    monkeypatch.setattr(mw, "WITNESS_LIMITS", dataclasses.replace(mw.WITNESS_LIMITS, max_members=len(KEYS),
                                                                  max_json_depth=2))
    with pytest.raises(mw.WitnessError, match="depth"):                 # every nested object value is depth 3
        mw.parse_witness(raw)
    monkeypatch.setattr(mw, "WITNESS_LIMITS", dataclasses.replace(mw.WITNESS_LIMITS, max_json_depth=3))
    with pytest.raises(mw.WitnessError, match="depth"):                 # members -> member -> value is depth 4
        mw.parse_witness(raw)
    monkeypatch.setattr(mw, "WITNESS_LIMITS", dataclasses.replace(mw.WITNESS_LIMITS, max_json_depth=4))
    assert mw.parse_witness(raw).member_keys == KEYS


@pytest.mark.parametrize("field,path", [
    ("release_id", ("source_release_identity", "release_id")),
    ("assignment_identity", ("s01_split_assignment", "assignment_identity")),
    ("capture_identity", ("source_owner_provenance", "capture_identity")),
])
def test_each_identity_label_is_bounded_at_exactly_128_utf8_bytes(field, path):
    for value in ("x" * 128, chr(0xE9) * 64):                           # 128 bytes, ASCII and two-byte: accepted
        doc = _doc()
        _set(path, value)(doc)
        assert mw.parse_witness(mw.canonical_witness_bytes(doc)).document[path[0]][field] == value
    for value in ("x" * 129, chr(0xE9) * 64 + "x"):                     # 129 bytes: refused
        doc = _doc()
        _set(path, value)(doc)
        with pytest.raises(mw.WitnessError, match="identity text"):
            mw.canonical_witness_bytes(doc)


def test_the_metadata_and_total_input_bounds_with_positive_controls(monkeypatch):
    raw = mw.canonical_witness_bytes(_doc())                             # split 10 bytes + provenance 3 bytes
    limits = mw.WITNESS_LIMITS
    monkeypatch.setattr(mw, "WITNESS_LIMITS", dataclasses.replace(limits, max_metadata_input_bytes=9))
    with pytest.raises(mw.WitnessError, match="metadata input bound"):
        mw.parse_witness(raw)
    monkeypatch.setattr(mw, "WITNESS_LIMITS", dataclasses.replace(limits, max_metadata_input_bytes=10,
                                                                  max_total_input_bytes=12))
    with pytest.raises(mw.WitnessError, match="total input bound"):
        mw.parse_witness(raw)
    monkeypatch.setattr(mw, "WITNESS_LIMITS", dataclasses.replace(limits, max_metadata_input_bytes=10,
                                                                  max_total_input_bytes=13))
    assert mw.parse_witness(raw).member_keys == KEYS


def test_the_module_is_pure_with_no_io_or_cryptography():
    tree = ast.parse(Path(mw.__file__).read_text(encoding="utf-8"))
    imported = {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    imported |= {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    assert imported == {"__future__", "dataclasses", "hashlib", "json", "re", "collections.abc", "typing"}
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    attributes = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    assert not names & {"open", "exec", "eval", "__import__"}
    assert not attributes & {"read_bytes", "read_text", "write_bytes", "write_text", "open", "run", "Popen"}
