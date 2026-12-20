"""Generated-only S01 structure controls; never open a project data root.

The lead runs these in the pinned CPU container. Temporary writable fixtures
bypass only the read-only-mount guard; its real refusal has a separate control.
Lexical counts below assert no scientific label or negative-row interpretation.
"""

import csv
import hashlib
import io
import json
import os
import zipfile
from itertools import product
from pathlib import Path

import pytest

from cxr_audit.data import padchest_gr
from cxr_audit.data import release_structure as rs

HEADER = b'generated_id,generated_split,"L,encoded","S""quoted",G,B\n'
COLUMNS = ["generated_id", "generated_split", "L,encoded", 'S"quoted', "G", "B"]
ROLES = {"labels": "L,encoded", "sentences": 'S"quoted', "groups": "G", "boxes": "B"}
MEMBER = "generated/master.csv"
PRIVATE = "GENERATED_PRIVATE_ROW_SENTINEL"
DEFAULT_BODY = f'{PRIVATE},train,[],"generated sentence",[],[]\n'.encode()
LITERAL_COLUMNS = [
    "generated_id", "generated_split", "label", "sentence_en", "label_group",
    "sentence_es", "boxes_count", "extra_boxes_count", "locations",
]
LITERAL_HEADER = (",".join(LITERAL_COLUMNS) + "\n").encode()
LITERAL_ROLES = {"labels": "label", "sentences": "sentence_en", "groups": "label_group", "boxes": None}
SHAPE_KEYS = ("labels_shape", "sentences_shape", "groups_shape", "boxes_shape")
LITERAL_LABEL_EXAMPLES = [
    ("", "EMPTY_TEXT"),
    (" \t\u2003", "WHITESPACE_ONLY"),
    ("[]", "EMPTY_BRACKETS_TEXT"),
    ("[GENERATED-LITERAL-LABEL]", "BRACKETED_OTHER_TEXT_NOT_DECODED"),
    ("GENERATED-LITERAL-OTHER", "OTHER_TEXT_NOT_DECODED"),
    ("null", "EXACT_NULL_SPELLING"),
    ("None", "EXACT_NONE_SPELLING"),
    ("nan", "EXACT_NAN_LOWER_SPELLING"),
    ("NaN", "EXACT_NAN_MIXED_SPELLING"),
]
COARSE_GROUP_EXAMPLES = [
    ("", "EMPTY_TEXT"),
    (" \t", "WHITESPACE_ONLY"),
    ("[ \n]", "EMPTY_BRACKETS_TEXT"),
    ("[GENERATED-LITERAL-GROUP]", "BRACKETED_OTHER_TEXT_NOT_DECODED"),
    ("GENERATED-LITERAL-GROUP", "OTHER_TEXT_NOT_DECODED"),
]
PRESENCE_SENTENCE_EXAMPLES = [
    ("", "EMPTY_TEXT"),
    (" \t\r\n", "WHITESPACE_ONLY"),
    (f'{PRIVATE}, "quoted"\r\ncontinuation', "NONEMPTY_TEXT"),
]


class FakeCode:
    """Only the execution-record interface, with explicit failure injection."""

    def __init__(self, fail_at=None):
        self.checks = 0
        self.fail_at = fail_at

    def require_unchanged(self):
        self.checks += 1
        if self.checks == self.fail_at:
            raise RuntimeError(PRIVATE)

    def record(self):
        return {"stage": "S01", "run_id": "generated-structure-control", "code_commit": "b" * 40}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def write_metadata(path, value):
    # Deliberately ordinary JSON, independent of the production serializer.
    raw = (json.dumps(value, indent=2, ensure_ascii=True) + "\n").encode()
    path.write_bytes(raw)
    return digest(raw)


def generated_release(tmp_path, payload=HEADER + DEFAULT_BODY, *, header=HEADER,
                      members=None, compression=zipfile.ZIP_DEFLATED, bound_member=MEMBER):
    """Every source and every receipt is generated under this test's tmp_path."""
    root = tmp_path / "generated_source"
    root.mkdir()
    memory = io.BytesIO()
    with zipfile.ZipFile(memory, "w", compression=compression) as archive:
        for name, content in members if members is not None else [(MEMBER, payload)]:
            archive.writestr(name, content)
    raw = memory.getvalue()
    source = root / "master_table.csv.zip"
    source.write_bytes(raw)
    receipt = {
        "schema": "cxr_audit.release_structure_source/1",
        "relative_path": "master_table.csv.zip",
        "bytes": len(raw),
        "sha256": digest(raw),
        "inventory_sha256": digest(b"generated inventory control, never a real inventory"),
        "zip_member": bound_member,
    }
    binding = {
        "schema": "cxr_audit.release_structure_binding/1",
        "source_sha256": digest(raw),
        "header_sha256": digest(header),
        "roles": dict(ROLES),
    }
    receipt_path = tmp_path / "generated_receipt.json"
    binding_path = tmp_path / "generated_binding.json"
    return {
        "source": source,
        "receipt": receipt,
        "binding": binding,
        "kwargs": {
            "source_receipt": receipt_path,
            "source_receipt_sha256": write_metadata(receipt_path, receipt),
            "structure_binding": binding_path,
            "structure_binding_sha256": write_metadata(binding_path, binding),
            "data_root": root,
            "out": tmp_path / "aggregate_report",
        },
    }


def repin(case, kind):
    path_key = "source_receipt" if kind == "receipt" else "structure_binding"
    case["kwargs"][path_key + "_sha256"] = write_metadata(case["kwargs"][path_key], case[kind])


def inspect(case, *, mode="header", code=None, **overrides):
    options = dict(case["kwargs"])
    if mode == "header":
        options.pop("structure_binding")
        options.pop("structure_binding_sha256")
    options.update(overrides)
    return rs.inspect_release_structure(mode=mode, code_execution=code or FakeCode(), **options)


def forbid_io(*args, **kwargs):
    pytest.fail("Refusal must precede generated source or metadata I/O")


def assert_failure(case, reason):
    out = case["kwargs"]["out"]
    assert json.loads((out / "failure.json").read_bytes()) == {
        "status": "INCOMPLETE_REFUSED", "reason": reason,
    }
    assert not (out / "report.json").exists()
    assert PRIVATE not in (out / "failure.json").read_text()


@pytest.fixture
def generated_io(monkeypatch):
    """These writable generated files are the only permitted guard bypass."""
    monkeypatch.setattr(rs, "_readonly_container_source", lambda path: None)


@pytest.mark.parametrize("terminator", [b"\n", b"\r\n"], ids=["lf", "crlf"])
@pytest.mark.parametrize("bom", [b"", b"\xef\xbb\xbf"], ids=["plain", "bom"])
@pytest.mark.parametrize("compression", [zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED])
@pytest.mark.parametrize("bound_member", [None, MEMBER], ids=["unique-member", "exact-member"])
def test_header_byte_domain_quoting_and_non_admission(
    tmp_path, generated_io, capsys, terminator, bom, compression, bound_member,
):
    header = bom + HEADER.rstrip(b"\n") + terminator
    # Invalid row UTF-8 is deliberate: header inspection must not decode rows.
    case = generated_release(tmp_path, header + b"\xff" + PRIVATE.encode(), header=header,
                             compression=compression, bound_member=bound_member)
    original = case["source"].read_bytes()
    code = FakeCode()
    report = inspect(case, code=code)
    assert report["header"] == {
        "sha256": digest(header), "columns": COLUMNS, "encoding": "utf-8",
        "bom": bool(bom), "terminator": "CRLF" if terminator == b"\r\n" else "LF",
        "dialect": "excel_comma_doublequote", "bytes": len(header),
    }
    assert report["source"] == {
        "bytes": len(original), "sha256_before": digest(original), "sha256_after": digest(original),
        "inventory_sha256": case["receipt"]["inventory_sha256"],
    }
    assert report["member_name_sha256"] == digest(MEMBER.encode())
    assert report["member_declared_bytes"] == len(header) + 1 + len(PRIVATE)
    assert report["member_crc_checked"] is False
    assert report["schema"] == "cxr_audit.release_structure_inspection/1"
    assert report["stage"] == "S01" and report["mode"] == "header"
    assert report["status"] == "OBSERVED_NOT_ADMITTED" and report["accepted"] is False
    assert report["cohort_membership"] == "NOT_ASSIGNED" and report["real_input_acceptance"] == "HELD"
    assert report["sealed_partition_outputs"] == "REFUSED"
    assert report["lexical_shapes"] == "NOT_A_LABEL_DECODER_OR_NEGATIVE_SENTENCE_CLASSIFIER"
    assert report["negative_policy"] == "UNCHANGED_NORMAL_STUDY_AND_EXACT_WHITELIST_ONLY"
    assert report["structure_binding_sha256"] is None
    assert report["code_execution"] == code.record() and code.checks == 3
    assert not {"total_rows", "patterns", "roles", "rows", "split_counts"} & report.keys()
    out = case["kwargs"]["out"]
    published = (out / "report.json").read_bytes()
    assert json.loads(published) == report
    assert (out / "report.json.pending").read_bytes() == published
    assert not (out / "failure.json").exists()
    assert case["source"].read_bytes() == original
    captured = capsys.readouterr()
    assert not captured.out and not captured.err
    assert PRIVATE not in published.decode() and MEMBER not in published.decode()
    assert str(case["source"]) not in published.decode()


def encode_rows(rows, terminator="\n", *, quoting=csv.QUOTE_MINIMAL):
    stream = io.StringIO(newline="")
    csv.writer(stream, lineterminator=terminator, quoting=quoting).writerows(rows)
    return stream.getvalue().encode()


def generated_literal_release(tmp_path, rows, *, terminator="\n", bom=b"", quoting=csv.QUOTE_MINIMAL):
    """Five synthetic ID/split/role fields followed by deliberately unbound decoys."""
    header = bom + LITERAL_HEADER.rstrip(b"\n") + terminator.encode()
    table = [list(row) + [
        "GENERATED-UNBOUND-SPANISH", "GENERATED-UNBOUND-BOXCOUNT",
        "GENERATED-UNBOUND-EXTRABOXCOUNT", "GENERATED-UNBOUND-LOCATIONS",
    ] for row in rows]
    case = generated_release(tmp_path, header + encode_rows(table, terminator, quoting=quoting), header=header)
    case["binding"].update(
        source_sha256=digest(case["source"].read_bytes()), header_sha256=digest(header), roles=dict(LITERAL_ROLES),
    )
    repin(case, "binding")
    case["generated_rows"] = table
    return case


def assert_literal_report(case, report, rows, original):
    """Contract and privacy assertions independent of the production classifiers."""
    assert report["schema"] == "cxr_audit.release_literal_diagnostics/1"
    assert report["mode"] == "literal-census" and report["diagnostic_profile"] == "literal_spellings_v1"
    assert report["pattern_cell_limit"] == 135
    assert report["stage"] == "S01" and report["status"] == "OBSERVED_NOT_ADMITTED"
    assert report["accepted"] is False and report["real_input_acceptance"] == "HELD"
    assert report["cohort_membership"] == "NOT_ASSIGNED" and report["sealed_partition_outputs"] == "REFUSED"
    assert report["negative_policy"] == "UNCHANGED_NORMAL_STUDY_AND_EXACT_WHITELIST_ONLY"
    assert report["lexical_shapes"] == "NOT_A_LABEL_DECODER_OR_NEGATIVE_SENTENCE_CLASSIFIER"
    assert report["census_scope"] == "WHOLE_TABLE_NO_FILTER_NO_SPLIT_BREAKDOWN"
    assert report["roles"] == LITERAL_ROLES and report["member_crc_checked"] is True
    assert {role: set(outcomes) for role, outcomes in report["dimension_outcomes"].items()} == {
        "labels": {outcome for _, outcome in LITERAL_LABEL_EXAMPLES},
        "groups": {outcome for _, outcome in COARSE_GROUP_EXAMPLES},
        "sentences": {outcome for _, outcome in PRESENCE_SENTENCE_EXAMPLES},
        "boxes": {"ROLE_NOT_BOUND"},
    }
    assert report["header"]["columns"] == LITERAL_COLUMNS
    assert report["header"]["sha256"] == case["binding"]["header_sha256"]
    assert report["source_receipt_sha256"] == case["kwargs"]["source_receipt_sha256"]
    assert report["structure_binding_sha256"] == case["kwargs"]["structure_binding_sha256"]
    assert report["source"] == {
        "bytes": len(original), "sha256_before": digest(original), "sha256_after": digest(original),
        "inventory_sha256": case["receipt"]["inventory_sha256"],
    }
    patterns = report["patterns"]
    assert len(patterns) <= report["pattern_cell_limit"]
    assert len({tuple(item[key] for key in SHAPE_KEYS) for item in patterns}) == len(patterns)
    for item in patterns:
        assert set(item) == {*SHAPE_KEYS, "count"}
        assert type(item["count"]) is int and item["count"] > 0
        assert item["labels_shape"] in {outcome for _, outcome in LITERAL_LABEL_EXAMPLES}
        assert item["groups_shape"] in {outcome for _, outcome in COARSE_GROUP_EXAMPLES}
        assert item["sentences_shape"] in {outcome for _, outcome in PRESENCE_SENTENCE_EXAMPLES}
        assert item["boxes_shape"] == "ROLE_NOT_BOUND"
    assert report["total_rows"] == sum(item["count"] for item in patterns) == len(rows)
    assert not {
        "rows", "examples", "row_hashes", "row_ids", "row_flags", "labels", "sentences",
        "per_split", "split_counts", "splits", "normal_count", "negative_count",
    } & report.keys()
    out = case["kwargs"]["out"]
    assert {path.name for path in out.iterdir()} == {"report.json", "report.json.pending"}
    published = (out / "report.json").read_bytes()
    assert json.loads(published) == report and (out / "report.json.pending").read_bytes() == published
    assert PRIVATE not in published.decode() and MEMBER not in published.decode()
    assert str(case["source"]) not in published.decode()
    assert str(case["kwargs"]["source_receipt"]) not in published.decode()
    assert str(case["kwargs"]["structure_binding"]) not in published.decode()
    for row in rows:
        for value in row:
            if "GENERATED" in value.upper():
                assert value not in published.decode()
                assert digest(value.encode()) not in published.decode()
        assert digest(encode_rows([row])) not in published.decode()
    for row in case["generated_rows"]:
        for terminator in ("\n", "\r\n"):
            assert digest(encode_rows([row], terminator)) not in published.decode()
    assert "GENERATED-UNBOUND" not in published.decode()
    assert case["source"].read_bytes() == original
    for kind, path_key in (("receipt", "source_receipt"), ("binding", "structure_binding")):
        assert json.loads(case["kwargs"][path_key].read_bytes()) == case[kind]
        assert digest(case["kwargs"][path_key].read_bytes()) == case["kwargs"][path_key + "_sha256"]


def assert_literal_refusal(case, reason, original):
    assert case["source"].read_bytes() == original
    out = case["kwargs"]["out"]
    if out.exists():
        assert {path.name for path in out.iterdir()} == {"failure.json"}
        assert_failure(case, reason)


@pytest.mark.parametrize("terminator", ["\n", "\r\n"], ids=["lf", "crlf"])
def test_census_conserves_logical_rows_across_all_simulated_splits_without_values(
    tmp_path, generated_io, capsys, terminator,
):
    rows = [
        ["GENERATED-ID-01", "train", "", "", "", ""],
        ["GENERATED-ID-02", "validation_select", "", "", "", ""],
        ["GENERATED-ID-03", "validation_gate", "[]", f'{PRIVATE}, "quoted"\nsecond line', "[]", "[]"],
        ["GENERATED-ID-04", "test", "[ \t]", "GENERATED-OTHER-SENTENCE\r\ncontinuation", "[ ]", "[\n]"],
        ["GENERATED-ID-05", "rsna", " \t", "  ", "[GENERATED-GROUP]", "[[0, 1, 2, 3]]"],
        ["GENERATED-ID-06", "mimic", "[GENERATED-LABEL]", "GENERATED-SENTENCE", "GENERATED-GROUP", ""],
        ["GENERATED-ID-07", "GENERATED-UNKNOWN-SPLIT", "null", "[]", "", " \t"],
        ["GENERATED-ID-08", "TrAiN", "[GENERATED-UNBALANCED", "[GENERATED-SENTENCE]", "[]", "[]"],
    ]
    header = HEADER.rstrip(b"\n") + terminator.encode()
    payload = header + encode_rows(rows, terminator)
    assert payload.count(b"\n") > len(rows) + 1
    case = generated_release(tmp_path, payload, header=header)
    report = inspect(case, mode="census")
    expected = {
        ("EMPTY_TEXT", "EMPTY_TEXT", "EMPTY_TEXT", "EMPTY_TEXT"): 2,
        ("EMPTY_BRACKETS_TEXT", "OTHER_TEXT_NOT_DECODED", "EMPTY_BRACKETS_TEXT", "EMPTY_BRACKETS_TEXT"): 2,
        ("WHITESPACE_ONLY", "WHITESPACE_ONLY", "BRACKETED_OTHER_TEXT_NOT_DECODED", "BRACKETED_OTHER_TEXT_NOT_DECODED"): 1,
        ("BRACKETED_OTHER_TEXT_NOT_DECODED", "OTHER_TEXT_NOT_DECODED", "OTHER_TEXT_NOT_DECODED", "EMPTY_TEXT"): 1,
        ("OTHER_TEXT_NOT_DECODED", "EMPTY_BRACKETS_TEXT", "EMPTY_TEXT", "WHITESPACE_ONLY"): 1,
        ("OTHER_TEXT_NOT_DECODED", "BRACKETED_OTHER_TEXT_NOT_DECODED", "EMPTY_BRACKETS_TEXT", "EMPTY_BRACKETS_TEXT"): 1,
    }
    keys = ("labels_shape", "sentences_shape", "groups_shape", "boxes_shape")
    actual = {tuple(pattern[key] for key in keys): pattern["count"] for pattern in report["patterns"]}
    assert actual == expected and len(report["patterns"]) == len(expected)
    assert all(set(pattern) == {*keys, "count"} for pattern in report["patterns"])
    assert report["total_rows"] == sum(actual.values()) == len(rows)
    assert report["census_scope"] == "WHOLE_TABLE_NO_FILTER_NO_SPLIT_BREAKDOWN"
    assert report["member_crc_checked"] is True and report["roles"] == ROLES
    assert report["source_receipt_sha256"] == case["kwargs"]["source_receipt_sha256"]
    assert report["structure_binding_sha256"] == case["kwargs"]["structure_binding_sha256"]
    assert report["accepted"] is False and report["real_input_acceptance"] == "HELD"
    published = (case["kwargs"]["out"] / "report.json").read_text()
    assert json.loads(published) == report
    assert {path.name for path in case["kwargs"]["out"].iterdir()} == {"report.json", "report.json.pending"}
    assert "GENERATED" not in published
    for row in rows:
        assert row[0] not in published
        assert digest(row[0].encode()) not in published
        assert digest(encode_rows([row], terminator)) not in published
        for value in row[2:]:
            if "GENERATED" in value:
                assert value not in published
    assert PRIVATE not in published and "GENERATED-UNKNOWN-SPLIT" not in published
    assert not {"rows", "examples", "row_hashes", "row_ids", "per_split", "split_counts", "splits"} & report.keys()
    captured = capsys.readouterr()
    assert not captured.out and not captured.err


def test_unbound_optional_roles_are_explicit_not_inferred_from_present_columns(tmp_path, generated_io):
    case = generated_release(tmp_path)
    case["binding"]["roles"].update(groups=None, boxes=None)
    repin(case, "binding")
    report = inspect(case, mode="census")
    assert report["total_rows"] == 1
    assert report["patterns"] == [{
        "labels_shape": "EMPTY_BRACKETS_TEXT", "sentences_shape": "OTHER_TEXT_NOT_DECODED",
        "groups_shape": "ROLE_NOT_BOUND", "boxes_shape": "ROLE_NOT_BOUND", "count": 1,
    }]
    assert report["roles"] == {**ROLES, "groups": None, "boxes": None}


@pytest.mark.parametrize("terminator,bom", [("\n", b""), ("\r\n", b"\xef\xbb\xbf")], ids=["lf", "bom-crlf"])
def test_literal_census_covers_the_fixed_cell_domain_and_conserves_all_generated_rows(
    tmp_path, generated_io, capsys, terminator, bom,
):
    splits = ("train", "validation_select", "validation_gate", "test", "rsna", "mimic", "GENERATED-SPLIT", "TrAiN")
    rows, expected = [], {}
    for index, (label, group, sentence) in enumerate(product(
        LITERAL_LABEL_EXAMPLES, COARSE_GROUP_EXAMPLES, PRESENCE_SENTENCE_EXAMPLES,
    )):
        rows.append([f"GENERATED-CELL-ID-{index}", splits[index % len(splits)], label[0], sentence[0], group[0]])
        expected[(label[1], sentence[1], group[1], "ROLE_NOT_BOUND")] = 1
    # Repeated cells across a sealed-name and unknown split remain whole-table counts.
    rows.extend([
        ["GENERATED-DUPLICATE-FIRST", "validation_gate", *rows[0][2:]],
        ["GENERATED-DUPLICATE-LAST", "GENERATED-UNMATCHED-SPLIT", *rows[-1][2:]],
    ])
    expected[("EMPTY_TEXT", "EMPTY_TEXT", "EMPTY_TEXT", "ROLE_NOT_BOUND")] += 1
    expected[("EXACT_NAN_MIXED_SPELLING", "NONEMPTY_TEXT", "OTHER_TEXT_NOT_DECODED", "ROLE_NOT_BOUND")] += 1
    case = generated_literal_release(tmp_path, rows, terminator=terminator, bom=bom)
    original = case["source"].read_bytes()
    report = inspect(case, mode="literal-census")
    actual = {tuple(item[key] for key in SHAPE_KEYS): item["count"] for item in report["patterns"]}
    assert actual == expected and len(actual) == report["pattern_cell_limit"]
    assert_literal_report(case, report, rows, original)
    captured = capsys.readouterr()
    assert not captured.out and not captured.err


@pytest.mark.parametrize("value,outcome", [
    *LITERAL_LABEL_EXAMPLES,
    ("Null", "OTHER_TEXT_NOT_DECODED"),
    ("NULL", "OTHER_TEXT_NOT_DECODED"),
    ("nULL", "OTHER_TEXT_NOT_DECODED"),
    ("none", "OTHER_TEXT_NOT_DECODED"),
    ("NONE", "OTHER_TEXT_NOT_DECODED"),
    ("Nan", "OTHER_TEXT_NOT_DECODED"),
    ("NAN", "OTHER_TEXT_NOT_DECODED"),
    ("nAn", "OTHER_TEXT_NOT_DECODED"),
    (" null", "OTHER_TEXT_NOT_DECODED"),
    ("null ", "OTHER_TEXT_NOT_DECODED"),
    (" None", "OTHER_TEXT_NOT_DECODED"),
    ("None\t", "OTHER_TEXT_NOT_DECODED"),
    ("\tnan", "OTHER_TEXT_NOT_DECODED"),
    ("nan\n", "OTHER_TEXT_NOT_DECODED"),
    (" NaN", "OTHER_TEXT_NOT_DECODED"),
    ("NaN\r\n", "OTHER_TEXT_NOT_DECODED"),
    ("\u00a0null", "OTHER_TEXT_NOT_DECODED"),
    ("null\u200b", "OTHER_TEXT_NOT_DECODED"),
    ("\uff4e\uff55\uff4c\uff4c", "OTHER_TEXT_NOT_DECODED"),
    ("n\u0430n", "OTHER_TEXT_NOT_DECODED"),
    ("Na\u0301N", "OTHER_TEXT_NOT_DECODED"),
    ("NA", "OTHER_TEXT_NOT_DECODED"),
    ("N/A", "OTHER_TEXT_NOT_DECODED"),
    ("na", "OTHER_TEXT_NOT_DECODED"),
    ("n/a", "OTHER_TEXT_NOT_DECODED"),
    ("<NA>", "OTHER_TEXT_NOT_DECODED"),
    ("\\N", "OTHER_TEXT_NOT_DECODED"),
    ('"null"', "OTHER_TEXT_NOT_DECODED"),
    ("'None'", "OTHER_TEXT_NOT_DECODED"),
    ('"nan"', "OTHER_TEXT_NOT_DECODED"),
    ("'NaN'", "OTHER_TEXT_NOT_DECODED"),
    ("[null]", "BRACKETED_OTHER_TEXT_NOT_DECODED"),
    ("[None]", "BRACKETED_OTHER_TEXT_NOT_DECODED"),
    ("[nan]", "BRACKETED_OTHER_TEXT_NOT_DECODED"),
    ("[NaN]", "BRACKETED_OTHER_TEXT_NOT_DECODED"),
    ('["null"]', "BRACKETED_OTHER_TEXT_NOT_DECODED"),
    ("['None']", "BRACKETED_OTHER_TEXT_NOT_DECODED"),
    ("[null", "OTHER_TEXT_NOT_DECODED"),
    ("null]", "OTHER_TEXT_NOT_DECODED"),
    (" [null]", "OTHER_TEXT_NOT_DECODED"),
    ("[null] ", "OTHER_TEXT_NOT_DECODED"),
    ("[ \t\n]", "EMPTY_BRACKETS_TEXT"),
    (" [] ", "OTHER_TEXT_NOT_DECODED"),
    ("{'GENERATED-UNMATCHED': None}", "OTHER_TEXT_NOT_DECODED"),
    ("__import__('GENERATED-DO-NOT-EVAL')", "OTHER_TEXT_NOT_DECODED"),
])
def test_literal_labels_use_only_exact_full_field_spellings(tmp_path, generated_io, value, outcome):
    rows = [["GENERATED-SPELLING-ID", "GENERATED-SPELLING-SPLIT", value, "None", "null"]]
    case = generated_literal_release(tmp_path, rows)
    original = case["source"].read_bytes()
    report = inspect(case, mode="literal-census")
    assert report["patterns"] == [{
        "labels_shape": outcome, "sentences_shape": "NONEMPTY_TEXT",
        "groups_shape": "OTHER_TEXT_NOT_DECODED", "boxes_shape": "ROLE_NOT_BOUND", "count": 1,
    }]
    assert_literal_report(case, report, rows, original)


@pytest.mark.parametrize("quoting", [csv.QUOTE_MINIMAL, csv.QUOTE_ALL], ids=["ordinary-csv", "quoted-csv"])
def test_literal_csv_quoting_does_not_become_a_field_value_decoder(tmp_path, generated_io, quoting):
    rows = [
        ["GENERATED-BARE-FIELD", "train", "null", "", "null"],
        ["GENERATED-QUOTES-IN-FIELD", "test", '"null"', "", '"null"'],
    ]
    case = generated_literal_release(tmp_path, rows, quoting=quoting)
    original = case["source"].read_bytes()
    report = inspect(case, mode="literal-census")
    assert {tuple(item[key] for key in SHAPE_KEYS): item["count"] for item in report["patterns"]} == {
        ("EXACT_NULL_SPELLING", "EMPTY_TEXT", "OTHER_TEXT_NOT_DECODED", "ROLE_NOT_BOUND"): 1,
        ("OTHER_TEXT_NOT_DECODED", "EMPTY_TEXT", "OTHER_TEXT_NOT_DECODED", "ROLE_NOT_BOUND"): 1,
    }
    assert_literal_report(case, report, rows, original)


@pytest.mark.parametrize("sentence,outcome", [
    *PRESENCE_SENTENCE_EXAMPLES,
    ("\u00a0\u2003", "WHITESPACE_ONLY"),
    ("\u200b", "NONEMPTY_TEXT"),
    ("[]", "NONEMPTY_TEXT"),
    ("[ \t]", "NONEMPTY_TEXT"),
    ("null", "NONEMPTY_TEXT"),
    ("None", "NONEMPTY_TEXT"),
    ("nan", "NONEMPTY_TEXT"),
    ("NaN", "NONEMPTY_TEXT"),
    ("NA", "NONEMPTY_TEXT"),
    ("N/A", "NONEMPTY_TEXT"),
    ("Normal", "NONEMPTY_TEXT"),
])
def test_literal_sentences_have_presence_only_without_label_or_group_inference(
    tmp_path, generated_io, sentence, outcome,
):
    rows = [["GENERATED-PRESENCE-ID", "mimic", "nan", sentence, "NaN"]]
    case = generated_literal_release(tmp_path, rows)
    original = case["source"].read_bytes()
    report = inspect(case, mode="literal-census")
    assert report["patterns"] == [{
        "labels_shape": "EXACT_NAN_LOWER_SPELLING", "sentences_shape": outcome,
        "groups_shape": "OTHER_TEXT_NOT_DECODED", "boxes_shape": "ROLE_NOT_BOUND", "count": 1,
    }]
    assert_literal_report(case, report, rows, original)


@pytest.mark.parametrize("normal,arbitrary,outcome", [
    ("Normal", "GENERATED-ARBITRARY-TEXT", "OTHER_TEXT_NOT_DECODED"),
    ("normal", "generated-arbitrary-text", "OTHER_TEXT_NOT_DECODED"),
    (" Normal ", " GENERATED-ARBITRARY-TEXT ", "OTHER_TEXT_NOT_DECODED"),
    ("[Normal]", "[GENERATED-ARBITRARY-TEXT]", "BRACKETED_OTHER_TEXT_NOT_DECODED"),
    ('["Normal"]', '["GENERATED-ARBITRARY-TEXT"]', "BRACKETED_OTHER_TEXT_NOT_DECODED"),
    ("['Normal']", "['GENERATED-ARBITRARY-TEXT']", "BRACKETED_OTHER_TEXT_NOT_DECODED"),
    ("[ Normal ]", "[ GENERATED-ARBITRARY-TEXT ]", "BRACKETED_OTHER_TEXT_NOT_DECODED"),
    ("[Normal", "[GENERATED-ARBITRARY-TEXT", "OTHER_TEXT_NOT_DECODED"),
])
def test_literal_groups_treat_normal_and_arbitrary_text_identically(tmp_path, generated_io, normal, arbitrary, outcome):
    rows = [
        ["GENERATED-NORMAL-CONTROL", "validation_gate", "None", "", normal],
        ["GENERATED-ARBITRARY-CONTROL", "GENERATED-UNMATCHED-SPLIT", "None", "", arbitrary],
    ]
    case = generated_literal_release(tmp_path, rows)
    original = case["source"].read_bytes()
    report = inspect(case, mode="literal-census")
    assert report["patterns"] == [{
        "labels_shape": "EXACT_NONE_SPELLING", "sentences_shape": "EMPTY_TEXT",
        "groups_shape": outcome, "boxes_shape": "ROLE_NOT_BOUND", "count": len(rows),
    }]
    assert_literal_report(case, report, rows, original)


@pytest.mark.parametrize("roles", [
    None, [], "label", True, {},
    *[{key: value for key, value in LITERAL_ROLES.items() if key != omitted} for omitted in LITERAL_ROLES],
    *[{**LITERAL_ROLES, role: None} for role in ("labels", "sentences", "groups")],
    {**LITERAL_ROLES, "labels": "label_group", "groups": "label"},
    {**LITERAL_ROLES, "labels": "sentence_en", "sentences": "label"},
    {**LITERAL_ROLES, "sentences": "sentence_es"},
    {**LITERAL_ROLES, "sentences": "label"},
    {**LITERAL_ROLES, "labels": "generated_id"},
    {**LITERAL_ROLES, "groups": "generated_split"},
    {**LITERAL_ROLES, "labels": "Label"},
    {**LITERAL_ROLES, "labels": " label"},
    {**LITERAL_ROLES, "groups": "GENERATED-ABSENT-COLUMN"},
    {**LITERAL_ROLES, "labels": ["label"]},
    {**LITERAL_ROLES, "groups": False},
    {**LITERAL_ROLES, "boxes": False},
    *[{**LITERAL_ROLES, "boxes": column} for column in ("boxes_count", "extra_boxes_count", "locations")],
    {**LITERAL_ROLES, "identifier": "generated_id"},
])
def test_literal_role_profile_refuses_before_any_source_access(tmp_path, monkeypatch, capsys, roles):
    case = generated_literal_release(tmp_path, [["GENERATED-ROLE-ID", "test", "null", "", "Normal"]])
    original = case["source"].read_bytes()
    case["binding"]["roles"] = roles
    repin(case, "binding")
    monkeypatch.setattr(rs, "_read_source", forbid_io)
    monkeypatch.setattr(rs, "_readonly_container_source", forbid_io)
    reason = "STRUCTURE_LITERAL_ROLE_PROFILE_REFUSED"
    with pytest.raises(rs.ReleaseStructureError, match=f"^{reason}$"):
        inspect(case, mode="literal-census")
    assert_literal_refusal(case, reason, original)
    captured = capsys.readouterr()
    assert not captured.out and not captured.err


def test_literal_missing_roles_object_refuses_before_source_access(tmp_path, monkeypatch):
    case = generated_literal_release(tmp_path, [])
    original = case["source"].read_bytes()
    case["binding"].pop("roles")
    repin(case, "binding")
    monkeypatch.setattr(rs, "_read_source", forbid_io)
    reason = "STRUCTURE_LITERAL_ROLE_PROFILE_REFUSED"
    with pytest.raises(rs.ReleaseStructureError, match=f"^{reason}$"):
        inspect(case, mode="literal-census")
    assert_literal_refusal(case, reason, original)


@pytest.mark.parametrize("change,reason", [
    ("receipt_metadata_pin", "STRUCTURE_METADATA_PIN_MISMATCH"),
    ("binding_metadata_pin", "STRUCTURE_METADATA_PIN_MISMATCH"),
    ("source_hash", "STRUCTURE_SOURCE_PIN_MISMATCH"),
    ("source_bytes", "STRUCTURE_SOURCE_IDENTITY_REFUSED"),
    ("binding_source_hash", "STRUCTURE_BINDING_REFUSED"),
    ("binding_header_hash", "STRUCTURE_BINDING_REFUSED"),
    ("header_without_terminator_hash", "STRUCTURE_BINDING_REFUSED"),
])
def test_literal_pins_bind_exact_metadata_source_and_header_bytes(tmp_path, generated_io, monkeypatch, change, reason):
    case = generated_literal_release(tmp_path, [["GENERATED-PIN-ID", "test", "None", "", "[]"]])
    original = case["source"].read_bytes()
    if change.endswith("metadata_pin"):
        pin = "source_receipt_sha256" if change == "receipt_metadata_pin" else "structure_binding_sha256"
        case["kwargs"][pin] = "0" * 64
        monkeypatch.setattr(rs, "_read_source", forbid_io)
    elif change in ("source_hash", "source_bytes"):
        case["receipt"]["sha256" if change == "source_hash" else "bytes"] = (
            "0" * 64 if change == "source_hash" else len(original) + 1
        )
        repin(case, "receipt")
    else:
        key = "source_sha256" if change == "binding_source_hash" else "header_sha256"
        case["binding"][key] = digest(LITERAL_HEADER.rstrip(b"\n")) if change == "header_without_terminator_hash" else "0" * 64
        repin(case, "binding")
    with pytest.raises(rs.ReleaseStructureError, match=f"^{reason}$"):
        inspect(case, mode="literal-census")
    assert_literal_refusal(case, reason, original)
    if change.endswith("metadata_pin"):
        assert not case["kwargs"]["out"].exists()


def test_literal_empty_table_has_no_invented_pattern_cells(tmp_path, generated_io):
    case = generated_literal_release(tmp_path, [])
    original = case["source"].read_bytes()
    report = inspect(case, mode="literal-census")
    assert report["patterns"] == []
    assert_literal_report(case, report, [], original)


@pytest.mark.parametrize("mode", ["header", "census"])
def test_literal_profile_does_not_refine_legacy_report_contracts(tmp_path, generated_io, mode):
    rows = [["GENERATED-LEGACY-ID", "test", "null", "[]", "NaN"]]
    case = generated_literal_release(tmp_path, rows)
    original = case["source"].read_bytes()
    report = inspect(case, mode=mode)
    assert report["schema"] == "cxr_audit.release_structure_inspection/1" and report["mode"] == mode
    assert not {"diagnostic_profile", "pattern_cell_limit", "dimension_outcomes"} & report.keys()
    if mode == "header":
        assert "patterns" not in report and "total_rows" not in report and "roles" not in report
    else:
        assert report["patterns"] == [{
            "labels_shape": "OTHER_TEXT_NOT_DECODED", "sentences_shape": "EMPTY_BRACKETS_TEXT",
            "groups_shape": "OTHER_TEXT_NOT_DECODED", "boxes_shape": "ROLE_NOT_BOUND", "count": len(rows),
        }]
    assert case["source"].read_bytes() == original
    published = (case["kwargs"]["out"] / "report.json").read_bytes()
    assert json.loads(published) == report and PRIVATE not in published.decode()
    assert rows[0][0] not in published.decode()


@pytest.mark.parametrize("change,reason", [
    ("hash", "STRUCTURE_SOURCE_PIN_MISMATCH"),
    ("size", "STRUCTURE_SOURCE_IDENTITY_REFUSED"),
])
def test_source_pin_failures_preserve_source_and_fixed_failure(tmp_path, generated_io, change, reason):
    case = generated_release(tmp_path)
    original = case["source"].read_bytes()
    if change == "hash":
        case["receipt"]["sha256"] = "0" * 64
    else:
        case["receipt"]["bytes"] += 1
    repin(case, "receipt")
    with pytest.raises(rs.ReleaseStructureError, match=f"^{reason}$"):
        inspect(case)
    assert_failure(case, reason)
    assert case["source"].read_bytes() == original


@pytest.mark.parametrize("metadata", ["receipt", "binding"])
def test_metadata_pin_failure_precedes_source_access_and_output_creation(tmp_path, monkeypatch, metadata):
    case = generated_release(tmp_path)
    pin = "source_receipt_sha256" if metadata == "receipt" else "structure_binding_sha256"
    case["kwargs"][pin] = "0" * 64
    monkeypatch.setattr(rs, "_read_source", forbid_io)
    with pytest.raises(rs.ReleaseStructureError, match="^STRUCTURE_METADATA_PIN_MISMATCH$"):
        inspect(case, mode="census")
    assert not case["kwargs"]["out"].exists()


@pytest.mark.parametrize("header,reason", [
    (b"A,A\n", "STRUCTURE_HEADER_AMBIGUOUS"),
    (b"A,,B\n", "STRUCTURE_HEADER_AMBIGUOUS"),
    (b" A,B\n", "STRUCTURE_HEADER_AMBIGUOUS"),
    (b"A;B\n", "STRUCTURE_CSV_DIALECT_AMBIGUOUS"),
    (b"A\tB\n", "STRUCTURE_HEADER_AMBIGUOUS"),
    (b"A,B\rC\n", "STRUCTURE_HEADER_FRAMING_REFUSED"),
    (b'"A,B\n', "STRUCTURE_PRIVATE_INPUT_REFUSED"),
    (b"\xff,B\n", "STRUCTURE_PRIVATE_INPUT_REFUSED"),
])
def test_ambiguous_or_malformed_header_has_no_private_exception_text(tmp_path, generated_io, header, reason):
    case = generated_release(tmp_path, header + PRIVATE.encode(), header=header)
    with pytest.raises(rs.ReleaseStructureError, match=f"^{reason}$"):
        inspect(case)
    assert_failure(case, reason)


@pytest.mark.parametrize("members,bound_member,reason", [
    ([(MEMBER, HEADER), ("extra.csv", HEADER)], MEMBER, "STRUCTURE_ZIP_MEMBER_AMBIGUOUS"),
    ([(MEMBER, HEADER), ("extra.json", b"{}")], MEMBER, "STRUCTURE_ZIP_MEMBER_AMBIGUOUS"),
    ([(MEMBER, HEADER)], "other.csv", "STRUCTURE_MEMBER_BINDING_REFUSED"),
    ([("generated/table.txt", HEADER)], None, "STRUCTURE_MEMBER_BINDING_REFUSED"),
    ([("../generated.csv", HEADER)], None, "STRUCTURE_ZIP_DIRECTORY_REFUSED"),
    ([("/generated.csv", HEADER)], None, "STRUCTURE_ZIP_DIRECTORY_REFUSED"),
    ([("generated\\table.csv", HEADER)], None, "STRUCTURE_ZIP_DIRECTORY_REFUSED"),
    ([(MEMBER, b"")], MEMBER, "STRUCTURE_ZIP_MEMBER_REFUSED"),
])
def test_member_binding_cannot_resolve_a_multi_file_or_unsafe_archive(
    tmp_path, generated_io, members, bound_member, reason,
):
    case = generated_release(tmp_path, members=members, bound_member=bound_member)
    with pytest.raises(rs.ReleaseStructureError, match=f"^{reason}$"):
        inspect(case)
    assert_failure(case, reason)


def test_duplicate_zip_member_names_are_not_silently_selected(tmp_path, generated_io):
    with pytest.warns(UserWarning, match="Duplicate name"):
        case = generated_release(tmp_path, members=[(MEMBER, HEADER), (MEMBER, HEADER + DEFAULT_BODY)])
    with pytest.raises(rs.ReleaseStructureError, match="^STRUCTURE_ZIP_DIRECTORY_REFUSED$"):
        inspect(case)
    assert_failure(case, "STRUCTURE_ZIP_DIRECTORY_REFUSED")


def test_non_zip_format_with_matching_generated_receipt_is_refused(tmp_path, generated_io):
    case = generated_release(tmp_path)
    raw = (PRIVATE + " not a ZIP archive").encode()
    case["source"].write_bytes(raw)
    case["receipt"].update(bytes=len(raw), sha256=digest(raw))
    repin(case, "receipt")
    with pytest.raises(rs.ReleaseStructureError, match="^STRUCTURE_PRIVATE_INPUT_REFUSED$"):
        inspect(case)
    assert_failure(case, "STRUCTURE_PRIVATE_INPUT_REFUSED")


@pytest.mark.parametrize("body,reason", [
    (f"{PRIVATE},test,[],sentence,[]\n".encode(), "STRUCTURE_ROW_WIDTH_REFUSED"),
    (f"{PRIVATE},validation_gate,[],sentence,[],[],extra\n".encode(), "STRUCTURE_ROW_WIDTH_REFUSED"),
    (f'{PRIVATE},test,[],"unterminated\n'.encode(), "STRUCTURE_PRIVATE_INPUT_REFUSED"),
    (PRIVATE.encode() + b",test,[],\xff,[],[]\n", "STRUCTURE_PRIVATE_INPUT_REFUSED"),
])
def test_census_validates_entire_table_including_late_nontrain_rows(tmp_path, generated_io, body, reason):
    case = generated_release(tmp_path, HEADER + DEFAULT_BODY + body)
    previous_limit = csv.field_size_limit()
    with pytest.raises(rs.ReleaseStructureError, match=f"^{reason}$"):
        inspect(case, mode="census")
    assert csv.field_size_limit() == previous_limit
    assert_failure(case, reason)


@pytest.mark.parametrize("change,reason", [
    ("wrong_source", "STRUCTURE_BINDING_REFUSED"),
    ("wrong_header", "STRUCTURE_BINDING_REFUSED"),
    ("missing_roles", "STRUCTURE_BINDING_REFUSED"),
    ("missing_optional_role", "STRUCTURE_BINDING_REFUSED"),
    ("extra_decoder", "STRUCTURE_BINDING_REFUSED"),
    ("missing_labels", "STRUCTURE_ROLE_COLUMN_REQUIRED"),
    ("missing_sentences", "STRUCTURE_ROLE_COLUMN_REQUIRED"),
    ("unknown_labels", "STRUCTURE_ROLE_COLUMN_REQUIRED"),
    ("same_required_column", "STRUCTURE_ROLE_COLUMN_AMBIGUOUS"),
    ("reused_optional_column", "STRUCTURE_ROLE_COLUMN_AMBIGUOUS"),
    ("unknown_optional_column", "STRUCTURE_ROLE_COLUMN_AMBIGUOUS"),
])
def test_census_requires_exact_measured_binding_without_role_inference(tmp_path, generated_io, change, reason):
    case = generated_release(tmp_path)
    binding = case["binding"]
    if change == "wrong_source":
        binding["source_sha256"] = "0" * 64
    elif change == "wrong_header":
        binding["header_sha256"] = "0" * 64
    elif change == "missing_roles":
        binding.pop("roles")
    elif change == "missing_optional_role":
        binding["roles"].pop("boxes")
    elif change == "extra_decoder":
        binding["scientific_decoder"] = PRIVATE
    elif change == "missing_labels":
        binding["roles"]["labels"] = None
    elif change == "missing_sentences":
        binding["roles"]["sentences"] = None
    elif change == "unknown_labels":
        binding["roles"]["labels"] = "GENERATED_ABSENT_COLUMN"
    elif change == "same_required_column":
        binding["roles"]["sentences"] = ROLES["labels"]
    elif change == "reused_optional_column":
        binding["roles"]["boxes"] = ROLES["labels"]
    else:
        binding["roles"]["groups"] = "GENERATED_ABSENT_COLUMN"
    repin(case, "binding")
    with pytest.raises(rs.ReleaseStructureError, match=f"^{reason}$"):
        inspect(case, mode="census")
    assert_failure(case, reason)


@pytest.mark.parametrize("mode,extra,reason", [
    ("other", {}, "STRUCTURE_MODE_REFUSED"),
    ("census", {}, "STRUCTURE_BINDING_REQUIRED"),
    ("census", {"structure_binding": "generated.json"}, "STRUCTURE_BINDING_REQUIRED"),
    ("census", {"structure_binding_sha256": "0" * 64}, "STRUCTURE_BINDING_REQUIRED"),
    ("literal-census", {}, "STRUCTURE_BINDING_REQUIRED"),
    ("literal-census", {"structure_binding": "generated.json"}, "STRUCTURE_BINDING_REQUIRED"),
    ("literal-census", {"structure_binding_sha256": "0" * 64}, "STRUCTURE_BINDING_REQUIRED"),
    ("header", {"structure_binding": "generated.json"}, "STRUCTURE_OPTIONS_REFUSED"),
    ("header", {"structure_binding_sha256": "0" * 64}, "STRUCTURE_OPTIONS_REFUSED"),
])
def test_invalid_modes_and_missing_binding_refuse_before_any_source_io(tmp_path, monkeypatch, mode, extra, reason):
    monkeypatch.setattr(rs, "_load_metadata", forbid_io)
    monkeypatch.setattr(rs, "_read_source", forbid_io)
    code = FakeCode()
    with pytest.raises(rs.ReleaseStructureError, match=f"^{reason}$"):
        rs.inspect_release_structure(
            mode=mode, source_receipt=tmp_path / "absent.json", source_receipt_sha256="0" * 64,
            data_root=tmp_path / "absent_source", out=tmp_path / "aggregate_report", code_execution=code, **extra,
        )
    assert code.checks == 0 and not list(tmp_path.iterdir())


@pytest.mark.parametrize("component", [
    "train", "validation", "validation_select", "validation_gate", "test", "rsna", "mimic", "sealed", "TeSt",
])
@pytest.mark.parametrize("mode", ["header", "literal-census"])
def test_partitioned_destination_refuses_before_metadata_or_source_io(tmp_path, monkeypatch, component, mode):
    monkeypatch.setattr(rs, "_load_metadata", forbid_io)
    monkeypatch.setattr(rs, "_read_source", forbid_io)
    binding = {} if mode == "header" else {
        "structure_binding": tmp_path / "absent_binding.json", "structure_binding_sha256": "0" * 64,
    }
    with pytest.raises(rs.ReleaseStructureError, match="^STRUCTURE_PARTITIONED_OUTPUT_REFUSED$"):
        rs.inspect_release_structure(
            mode=mode, source_receipt=tmp_path / "absent.json", source_receipt_sha256="0" * 64,
            data_root=tmp_path / "absent_source", out=tmp_path / component / "aggregate_report",
            code_execution=FakeCode(), **binding,
        )
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("destination", ["same", "inside", "ancestor"])
def test_source_output_overlap_refuses_before_any_source_io(tmp_path, monkeypatch, destination):
    root = tmp_path / "absent_source"
    out = {"same": root, "inside": root / "aggregate_report", "ancestor": tmp_path}[destination]
    monkeypatch.setattr(rs, "_load_metadata", forbid_io)
    monkeypatch.setattr(rs, "_read_source", forbid_io)
    with pytest.raises(rs.ReleaseStructureError, match="^STRUCTURE_INPUT_OUTPUT_OVERLAP$"):
        rs.inspect_release_structure(
            mode="header", source_receipt=tmp_path / "absent.json", source_receipt_sha256="0" * 64,
            data_root=root, out=out, code_execution=FakeCode(),
        )
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("relative", ["protocol/S05_RECIPE_LOCK.json", "uv.lock", "Dockerfile"])
def test_generated_protected_file_destination_is_never_overwritten(tmp_path, monkeypatch, relative):
    # These are generated stand-ins, never paths to the repository's real files.
    out = tmp_path / relative
    out.parent.mkdir(parents=True, exist_ok=True)
    original = b"GENERATED_PROTECTED_FILE_SENTINEL"
    out.write_bytes(original)
    monkeypatch.setattr(rs, "_load_metadata", forbid_io)
    monkeypatch.setattr(rs, "_read_source", forbid_io)
    with pytest.raises(rs.ReleaseStructureError, match="^STRUCTURE_OUTPUT_EXISTS$"):
        rs.inspect_release_structure(
            mode="header", source_receipt=tmp_path / "absent.json", source_receipt_sha256="0" * 64,
            data_root=tmp_path / "absent_source", out=out, code_execution=FakeCode(),
        )
    assert out.read_bytes() == original


@pytest.mark.parametrize("extra", [
    {"schema_only": True}, {"verify_folds": True}, {"inspect_heads": True},
    {"render_qc": True}, {"recover_publication": True}, {"unit_size": 1},
    {"inspect_zip_header": "synthetic_fixture"}, {"membership_witness": "synthetic_fixture"},
    {"binding": "generated.json"}, {"unit_cache": "generated-cache"},
    {"run_root": "generated-run-root"}, {"unknown_option": True},
])
@pytest.mark.parametrize("mode", ["header", "literal-census"])
def test_cohort_dispatch_rejects_mixed_modes_before_clean_code_or_source_io(tmp_path, monkeypatch, extra, mode):
    from cxr_audit.data.membership_capture import MembershipCaptureError
    from cxr_audit.data.zip_header import HeaderError

    monkeypatch.setattr(padchest_gr, "require_clean_checkout", forbid_io)
    monkeypatch.setattr(padchest_gr, "load_release", forbid_io)
    monkeypatch.setattr(rs, "inspect_release_structure", forbid_io)
    # Preserve the existing generated-mode refusal contracts when an old
    # selector is present; all routes must still refuse before any I/O.
    error, reason = (MembershipCaptureError, "N4_GENERATED_ONLY_OPTIONS_REQUIRED") if "membership_witness" in extra else (
        (HeaderError, "HEADER_GENERATED_ONLY_OPTIONS_REQUIRED") if "inspect_zip_header" in extra else
        (rs.ReleaseStructureError, "STRUCTURE_OPTIONS_REFUSED"))
    with pytest.raises(error, match=f"^{reason}$"):
        padchest_gr.cohort_build(
            run_id="generated-structure-control", inspect_release_structure=mode,
            source_receipt=tmp_path / "absent.json", source_receipt_sha256="0" * 64,
            data_root=tmp_path / "absent_source", out=tmp_path / "aggregate_report", **extra,
        )
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("key", [
    "source_receipt", "source_receipt_sha256", "structure_binding", "structure_binding_sha256",
])
def test_orphan_structure_options_do_not_fall_through_to_cohort_reads(tmp_path, monkeypatch, key):
    monkeypatch.setattr(padchest_gr, "require_clean_checkout", forbid_io)
    monkeypatch.setattr(padchest_gr, "load_release", forbid_io)
    monkeypatch.setattr(rs, "inspect_release_structure", forbid_io)
    with pytest.raises(rs.ReleaseStructureError, match="^STRUCTURE_MODE_REQUIRED$"):
        padchest_gr.cohort_build(run_id="generated-structure-control", **{key: str(tmp_path / "absent")})
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("mode", ["header", "literal-census"])
def test_real_readonly_guard_refuses_generated_writable_container_storage(tmp_path, mode):
    # No generated_io fixture: exercise the actual runtime guard on tmp_path.
    case = generated_release(tmp_path) if mode == "header" else generated_literal_release(tmp_path, [])
    before = case["source"].read_bytes()
    with pytest.raises(rs.ReleaseStructureError, match="^STRUCTURE_READONLY_SOURCE_REQUIRED$"):
        inspect(case, mode=mode)
    assert_failure(case, "STRUCTURE_READONLY_SOURCE_REQUIRED")
    assert case["source"].read_bytes() == before


@pytest.mark.parametrize("mode", ["header", "literal-census"])
def test_existing_output_directory_is_exclusive_and_unchanged(tmp_path, monkeypatch, mode):
    case = generated_release(tmp_path) if mode == "header" else generated_literal_release(tmp_path, [])
    out = case["kwargs"]["out"]
    out.mkdir()
    existing = out / "report.json"
    existing.write_bytes(b"GENERATED_PREEXISTING_REPORT")
    monkeypatch.setattr(rs, "_load_metadata", forbid_io)
    monkeypatch.setattr(rs, "_read_source", forbid_io)
    with pytest.raises(rs.ReleaseStructureError, match="^STRUCTURE_OUTPUT_EXISTS$"):
        inspect(case, mode=mode)
    assert existing.read_bytes() == b"GENERATED_PREEXISTING_REPORT"
    assert {path.name for path in out.iterdir()} == {"report.json"}


@pytest.mark.parametrize("fail_at", [1, 2, 3])
@pytest.mark.parametrize("mode", ["header", "literal-census"])
def test_code_drift_retains_incomplete_publication_and_refuses_retry(tmp_path, generated_io, fail_at, mode):
    case = generated_release(tmp_path) if mode == "header" else generated_literal_release(tmp_path, [])
    original = case["source"].read_bytes()
    code = FakeCode(fail_at=fail_at)
    with pytest.raises(rs.ReleaseStructureError, match="^STRUCTURE_PRIVATE_INPUT_REFUSED$"):
        inspect(case, code=code, mode=mode)
    assert code.checks == fail_at and case["source"].read_bytes() == original
    out = case["kwargs"]["out"]
    if fail_at == 1:
        assert not out.exists()
        return
    assert_failure(case, "STRUCTURE_PRIVATE_INPUT_REFUSED")
    pending = out / "report.json.pending"
    assert pending.exists() is (fail_at == 3)
    if fail_at == 3:
        pending_report = json.loads(pending.read_bytes())
        assert pending_report["accepted"] is False
        if mode == "literal-census":
            assert pending_report["schema"] == "cxr_audit.release_literal_diagnostics/1"
            assert pending_report["diagnostic_profile"] == "literal_spellings_v1"
            assert pending_report["pattern_cell_limit"] == 135
    retained = {path.name: path.read_bytes() for path in out.iterdir()}
    with pytest.raises(rs.ReleaseStructureError, match="^STRUCTURE_OUTPUT_EXISTS$"):
        inspect(case, mode=mode)
    assert {path.name: path.read_bytes() for path in out.iterdir()} == retained


@pytest.mark.parametrize("mode", ["header", "literal-census"])
def test_report_publication_race_preserves_other_writer_and_pending_bytes(tmp_path, generated_io, monkeypatch, mode):
    case = generated_release(tmp_path) if mode == "header" else generated_literal_release(tmp_path, [])
    original = case["source"].read_bytes()
    real_link = os.link
    other_writer = b"GENERATED_OTHER_WRITER_REPORT"

    def racing_link(source, destination, **kwargs):
        Path(destination).write_bytes(other_writer)
        return real_link(source, destination, **kwargs)

    monkeypatch.setattr(rs.os, "link", racing_link)
    with pytest.raises(rs.ReleaseStructureError, match="^STRUCTURE_PRIVATE_INPUT_REFUSED$"):
        inspect(case, mode=mode)
    out = case["kwargs"]["out"]
    assert (out / "report.json").read_bytes() == other_writer
    assert json.loads((out / "report.json.pending").read_bytes())["accepted"] is False
    assert json.loads((out / "failure.json").read_bytes()) == {
        "status": "INCOMPLETE_REFUSED", "reason": "STRUCTURE_PRIVATE_INPUT_REFUSED",
    }
    assert case["source"].read_bytes() == original
    retained = {path.name: path.read_bytes() for path in out.iterdir()}
    with pytest.raises(rs.ReleaseStructureError, match="^STRUCTURE_OUTPUT_EXISTS$"):
        inspect(case, mode=mode)
    assert {path.name: path.read_bytes() for path in out.iterdir()} == retained


@pytest.mark.parametrize("mutation", ["in_place", "replace_path"])
@pytest.mark.parametrize("parser_error", [False, True], ids=["valid-table", "invalid-late-row"])
@pytest.mark.parametrize("mode", ["census", "literal-census"])
def test_lasting_source_mutation_is_detected_even_when_csv_parsing_fails(
    tmp_path, generated_io, monkeypatch, mutation, parser_error, mode,
):
    if mode == "literal-census":
        rows = [["GENERATED-MUTATION-ID", "train", "null", "", "[]"]]
        if parser_error:
            rows.append([PRIVATE, "test", "too", "few"])
        case = generated_literal_release(tmp_path, rows)
    else:
        payload = HEADER + DEFAULT_BODY
        if parser_error:
            payload += f"{PRIVATE},test,too,few,fields\n".encode()
        case = generated_release(tmp_path, payload)
    original = case["source"].read_bytes()
    changed = b"!" + original[1:]
    parse = rs._archive_report
    observed = []

    def mutate_during_parse(raw, mode, receipt, binding):
        if mutation == "in_place":
            case["source"].write_bytes(changed)
        else:
            replacement = tmp_path / "generated_replacement.zip"
            replacement.write_bytes(changed)
            os.replace(replacement, case["source"])
        try:
            return parse(raw, mode, receipt, binding)
        except rs.ReleaseStructureError as error:
            observed.append(str(error))
            raise

    monkeypatch.setattr(rs, "_archive_report", mutate_during_parse)
    with pytest.raises(rs.ReleaseStructureError, match="^STRUCTURE_SOURCE_DRIFT$"):
        inspect(case, mode=mode)
    assert observed == (["STRUCTURE_ROW_WIDTH_REFUSED"] if parser_error else [])
    assert case["source"].read_bytes() == changed
    assert_failure(case, "STRUCTURE_SOURCE_DRIFT")
    assert not (case["kwargs"]["out"] / "report.json.pending").exists()
