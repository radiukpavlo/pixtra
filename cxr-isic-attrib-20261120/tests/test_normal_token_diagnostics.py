"""Generated-only M18-Q01 A controls, authored for the parent's CPU checks.

No source in this module is an original release. Public-profile metadata tests
use public reference dictionaries only. Positive publication tests explicitly
replace the fixed NORMAL_* profile with invented, test-local bytes and hashes;
the unchanged guard's rejection of that alternate profile is tested separately.
Nothing here grants scientific admission, a decoder, caller or signing authority.
"""

import copy
import csv
import hashlib
import io
import json
import os
import zipfile
from collections import Counter
from contextlib import contextmanager
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import pytest

from cxr_audit import cli, stages
from cxr_audit.data import padchest_gr
from cxr_audit.data import release_structure as rs

MODE = "normal-token-census"
SCALAR = "EXACT_NORMAL_SCALAR_TEXT"
JSON_SINGLETON = "EXACT_NORMAL_JSON_SINGLETON_TEXT"
PY_SINGLETON = "EXACT_NORMAL_PY_SINGLETON_TEXT"
UNRESOLVED = "OTHER_GROUP_TEXT_UNRESOLVED"
UNBOUND = "ROLE_NOT_BOUND"
GROUP_CASES = (
    ("Normal", SCALAR), ('["Normal"]', JSON_SINGLETON),
    ("['Normal']", PY_SINGLETON), ("GENERATED_PRIVATE_GROUP_UNRESOLVED", UNRESOLVED),
)
LABEL_CASES = (
    ("", "EMPTY_TEXT"), (" \t\u2003", "WHITESPACE_ONLY"),
    ("[ \t\n]", "EMPTY_BRACKETS_TEXT"),
    ("[GENERATED_PRIVATE_LABEL_BRACKET]", "BRACKETED_OTHER_TEXT_NOT_DECODED"),
    ("GENERATED_PRIVATE_LABEL_OTHER", "OTHER_TEXT_NOT_DECODED"),
    ("null", "EXACT_NULL_SPELLING"), ("None", "EXACT_NONE_SPELLING"),
    ("nan", "EXACT_NAN_LOWER_SPELLING"), ("NaN", "EXACT_NAN_MIXED_SPELLING"),
)
SENTENCE_CASES = (
    ("", "EMPTY_TEXT"), ("\u2003\u00a0\t\r\n", "WHITESPACE_ONLY"),
    ('GENERATED_PRIVATE_ENGLISH, "quoted"\r\ncontinuation', "NONEMPTY_TEXT"),
)
ROLES = {"labels": "label", "sentences": "sentence_en", "groups": "label_group", "boxes": None}
COLUMNS = (
    "generated_id", "generated_split", "label", "sentence_en", "label_group",
    "sentence_es", "boxes_count", "extra_boxes_count", "locations", "generated_extra",
)
HEADER = (",".join(COLUMNS) + "\n").encode()
MEMBER = "GENERATED_PRIVATE_MEMBER/table.csv"
PRIVATE = "GENERATED_PRIVATE_NATIVE_EXCEPTION_OR_PATH"
SHAPE_KEYS = ("labels_shape", "sentences_shape", "groups_shape", "boxes_shape")
PUBLIC_RECEIPT_PIN = "2c62fd2bc583ab790a6d0d9c2d638221a6f4bc6ebccfaf3f93c08ff9094a6451"
PUBLIC_BINDING_PIN = "b3c630c35d7e803ced30f295674bb5841a1838d2d1f256f5d65c0c59020ce299"
PUBLIC_RECEIPT = {
    "schema": "cxr_audit.release_structure_source/1", "relative_path": "master_table.csv.zip",
    "bytes": 590517, "sha256": "3e1d27c603f7b89d36dec0b69d03b45714deb5e6aa866ba0e008987c2f40d9ba",
    "inventory_sha256": "4fff05ce193c04393d42f75e7fc852e72893410a0f2f8883e0abd16efda542be",
    "zip_member": None,
}
PUBLIC_HEADER = {
    "sha256": "5b33e06c30860721619f402b4579344a573a4bb707fa456210ad786f125aa8fc",
    "columns": [
        "StudyID", "ImageID", "label", "boxes_count", "extra_boxes_count", "locations", "prior_study",
        "progression_status", "prior_imageID", "sentence_en", "sentence_es", "study_is_benchmark",
        "study_is_validation", "split", "PatientID", "patient_is_benchmark", "PatientBirth",
        "PatientSex_DICOM", "StudyDate_DICOM", "StudyDate", "PatientAge", "label_group", "Year",
    ],
    "encoding": "utf-8", "bom": False, "terminator": "LF", "dialect": "excel_comma_doublequote", "bytes": 291,
}
PUBLIC_BINDING = {
    "schema": "cxr_audit.release_structure_binding/1", "source_sha256": PUBLIC_RECEIPT["sha256"],
    "header_sha256": PUBLIC_HEADER["sha256"], "roles": ROLES,
}
REPORT_KEYS = {
    "header", "member_name_sha256", "member_declared_bytes", "member_crc_checked", "source",
    "diagnostic_profile", "pattern_cell_limit", "dimension_outcomes", "m18_pi_final_sha256",
    "m18_question_packet_sha256", "normal_pattern_text_sha256", "total_rows", "patterns", "roles",
    "census_scope", "schema", "stage", "status", "mode", "accepted", "source_receipt_sha256",
    "structure_binding_sha256", "code_execution", "pi_final_sha256", "da9_final_sha256",
    "negative_policy", "lexical_shapes", "sealed_partition_outputs", "cohort_membership",
    "real_input_acceptance", "limits", "limitations",
    "da9_scope_clarification_sha256", "primary_e2l_coverage",
}


class FakeCode:
    """Invented execution-record interface; no Git, subprocess or real checkout."""

    def __init__(self, fail_at=None):
        self.checks = 0
        self.fail_at = fail_at

    def require_unchanged(self):
        self.checks += 1
        if self.checks == self.fail_at:
            raise RuntimeError(PRIVATE)

    def record(self):
        return {"stage": "S01", "run_id": "generated-normal-control", "code_commit": "c" * 40}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def encode_rows(rows, terminator="\n", quoting=csv.QUOTE_ALL):
    # QUOTE_ALL is essential for bare CR inside a field with LF framing.
    stream = io.StringIO(newline="")
    csv.writer(stream, lineterminator=terminator, quoting=quoting).writerows(rows)
    return stream.getvalue().encode("utf-8")


def row(label="GENERATED_PRIVATE_LABEL", sentence="GENERATED_PRIVATE_SENTENCE", group="Normal", **changes):
    fields = dict(zip(COLUMNS, (
        "GENERATED_PRIVATE_ID", "GENERATED_PRIVATE_SPLIT", label, sentence, group,
        "GENERATED_PRIVATE_SPANISH", "GENERATED_PRIVATE_BOXCOUNT",
        "GENERATED_PRIVATE_EXTRABOXCOUNT", "GENERATED_PRIVATE_LOCATIONS", "GENERATED_PRIVATE_EXTRA",
    ), strict=True))
    fields.update(changes)
    return [fields[name] for name in COLUMNS]


def metadata_bytes(value):
    return (json.dumps(value, indent=2, ensure_ascii=True) + "\n").encode()


def repin_generated(case):
    """Pins describe only this test's invented source and metadata bytes."""
    raw = case["source"].read_bytes()
    case["receipt"].update(bytes=len(raw), sha256=digest(raw))
    case["binding"]["source_sha256"] = digest(raw)
    for name, option in (("receipt", "source_receipt"), ("binding", "structure_binding")):
        encoded = metadata_bytes(case[name])
        case["options"][option].write_bytes(encoded)
        case["options"][option + "_sha256"] = digest(encoded)


def generated_case(tmp_path, rows=None, *, body=None, physical_header=HEADER, members=None):
    """Only tmp_path is used; expected header remains the generated LF profile."""
    rows = [row()] if rows is None else rows
    payload = physical_header + (encode_rows(rows) if body is None else body)
    memory = io.BytesIO()
    with zipfile.ZipFile(memory, "w", compression=zipfile.ZIP_STORED) as archive:
        for name, content in ([(MEMBER, payload)] if members is None else members):
            archive.writestr(name, content)
    root = tmp_path / ("generated_source_" + PRIVATE)
    root.mkdir()
    source = root / "master_table.csv.zip"
    source.write_bytes(memory.getvalue())
    case = {
        "source": source, "rows": rows, "payload": payload,
        "header": {"sha256": digest(HEADER), "columns": list(COLUMNS), "encoding": "utf-8",
                   "bom": False, "terminator": "LF", "dialect": "excel_comma_doublequote", "bytes": len(HEADER)},
        "receipt": {"schema": "cxr_audit.release_structure_source/1", "relative_path": "master_table.csv.zip",
                    "bytes": 0, "sha256": "", "inventory_sha256": digest(b"invented inventory only"), "zip_member": None},
        "binding": {"schema": "cxr_audit.release_structure_binding/1", "source_sha256": "",
                    "header_sha256": digest(HEADER), "roles": dict(ROLES)},
        "options": {"data_root": root, "out": tmp_path / "aggregate_report",
                    "source_receipt": tmp_path / (PRIVATE + "_receipt.json"),
                    "structure_binding": tmp_path / (PRIVATE + "_binding.json")},
    }
    repin_generated(case)
    return case


def simulate_generated_profile(monkeypatch, case, *, records=None):
    """Test-local replacement, never a production option or original authority."""
    values = {
        "NORMAL_RECEIPT_PIN": case["options"]["source_receipt_sha256"],
        "NORMAL_BINDING_PIN": case["options"]["structure_binding_sha256"],
        "NORMAL_RECEIPT": copy.deepcopy(case["receipt"]), "NORMAL_HEADER": copy.deepcopy(case["header"]),
        "NORMAL_MEMBER_NAME_PIN": digest(MEMBER.encode()), "NORMAL_MEMBER_BYTES": len(case["payload"]),
        "NORMAL_RECORDS": len(case["rows"]) if records is None else records,
    }
    for name, value in values.items():
        monkeypatch.setattr(rs, name, value)


@pytest.fixture
def generated_io(monkeypatch):
    """Writable tmp_path only; the real read-only guard has separate controls."""
    monkeypatch.setattr(rs, "_readonly_container_source", lambda path: None)


def inspect(case, *, code=None, mode=MODE, **overrides):
    options = dict(case["options"])
    if mode == "header":
        options.pop("structure_binding")
        options.pop("structure_binding_sha256")
    options.update(overrides)
    return rs.inspect_release_structure(mode=mode, code_execution=code or FakeCode(), **options)


def forbidden(*args, **kwargs):
    pytest.fail("This guard must refuse before the downstream operation")


def shared_counts(rows, *, terminator="\n", quoting=csv.QUOTE_ALL):
    """Enter below authorization, through the unchanged shared CSV reader."""
    header = {"columns": list(COLUMNS)}
    payload = (",".join(COLUMNS) + terminator).encode() + encode_rows(rows, terminator, quoting)
    memory = io.BytesIO()
    with zipfile.ZipFile(memory, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(MEMBER, payload)
    positions = {name: COLUMNS.index(column) if column is not None else None for name, column in ROLES.items()}
    with (
        zipfile.ZipFile(io.BytesIO(memory.getvalue())) as archive,
        rs.table_rows(archive, archive.getinfo(MEMBER), header) as decoded,
    ):
        return rs._normal_counts(decoded, positions)


def assert_incomplete(case, reason, *, pending=False):
    out = case["options"]["out"]
    assert json.loads((out / "failure.json").read_bytes()) == {"status": "INCOMPLETE_REFUSED", "reason": reason}
    assert not (out / "report.json").exists()
    assert (out / "report.json.pending").exists() is pending


def assert_private_outputs(case, capsys, error=None):
    paths = [case["source"], case["options"]["source_receipt"], case["options"]["structure_binding"]]
    output = case["options"]["out"]
    raw = b"".join(path.read_bytes() for path in output.iterdir()) if output.exists() else b""
    captured = capsys.readouterr()
    assert not captured.out and not captured.err
    rendered = raw.decode("utf-8") + ("" if error is None else str(error))
    assert PRIVATE not in rendered and MEMBER not in rendered
    assert all(str(path) not in rendered for path in paths)
    for values in case["rows"]:
        for value in values:
            if "GENERATED_PRIVATE" in value:
                assert value not in rendered
            assert digest(value.encode()) not in rendered
        for terminator in ("\n", "\r\n"):
            assert digest(encode_rows([values], terminator)) not in rendered


def assert_report(case, report, expected):
    assert set(report) == REPORT_KEYS
    assert report["schema"] == "cxr_audit.release_normal_token_diagnostics/1" and report["mode"] == MODE
    assert report["diagnostic_profile"] == "m18_q01_a_normal_text_v1" and report["pattern_cell_limit"] == 108
    assert report["dimension_outcomes"] == {
        "groups": [SCALAR, JSON_SINGLETON, PY_SINGLETON, UNRESOLVED],
        "labels": [outcome for _, outcome in LABEL_CASES],
        "sentences": ["EMPTY_TEXT", "WHITESPACE_ONLY", "NONEMPTY_TEXT"], "boxes": [UNBOUND],
    }
    patterns = report["patterns"]
    actual = {tuple(cell[key] for key in SHAPE_KEYS): cell["count"] for cell in patterns}
    assert actual == expected and len(patterns) == len(expected) <= 108
    assert [tuple(cell[key] for key in SHAPE_KEYS) for cell in patterns] == sorted(expected)
    assert all(set(cell) == {*SHAPE_KEYS, "count"} and type(cell["count"]) is int and cell["count"] > 0 for cell in patterns)
    assert report["total_rows"] == sum(expected.values()) == len(case["rows"])
    assert report["roles"] == ROLES and report["member_crc_checked"] is True
    assert report["header"] == case["header"]
    source = case["source"].read_bytes()
    assert report["source"] == {
        "bytes": len(source), "sha256_before": digest(source), "sha256_after": digest(source),
        "inventory_sha256": case["receipt"]["inventory_sha256"],
    }
    assert report["member_name_sha256"] == digest(MEMBER.encode())
    assert report["member_declared_bytes"] == len(case["payload"])
    assert report["source_receipt_sha256"] == case["options"]["source_receipt_sha256"]
    assert report["structure_binding_sha256"] == case["options"]["structure_binding_sha256"]
    assert report["m18_pi_final_sha256"] == "e4cdf3db039fd7ca553875a2d4662f5df2f8b19e1a5d4eddf9aa44a7efd59e2a"
    assert report["m18_question_packet_sha256"] == "f7cccd62680b3a5469f891f856288f8be1227d5e8cb5e36a8b99aa9af19b3620"
    assert report["normal_pattern_text_sha256"] == "bd774faa91a1f277dea07eeb3251803a87540f2472dc185aa20d713dd486e4d9"
    assert report["status"] == "OBSERVED_NOT_ADMITTED" and report["accepted"] is False
    assert report["stage"] == "S01" and report["real_input_acceptance"] == "HELD"
    assert report["cohort_membership"] == "NOT_ASSIGNED" and report["sealed_partition_outputs"] == "REFUSED"
    assert report["census_scope"] == "WHOLE_TABLE_NO_FILTER_NO_SPLIT_BREAKDOWN"
    assert report["negative_policy"] == "UNCHANGED_D8_TIERED_NEGATIVES_V3_PRIMARY_AND_WHITELIST_ONLY_SENSITIVITY"
    assert report["da9_scope_clarification_sha256"] == "3d930e56f898d0a2d3bc7d0a3a01f1edadebbe0719b9130514b85cab36c5ec3b"
    assert report["primary_e2l_coverage"] == "PRIMARY_E2L_COVERAGE_UNRESOLVED"
    assert report["lexical_shapes"] == "NOT_A_LABEL_DECODER_OR_NEGATIVE_SENTENCE_CLASSIFIER"
    assert set(report["code_execution"]) == {"stage", "run_id", "code_commit"}
    assert set(report["limits"]) == {"archive_bytes", "member_bytes", "header_bytes", "field_characters", "rows"}
    assert all(type(value) is int and value > 0 for value in report["limits"].values())
    assert any("physical decoder" in value and "category absence" in value for value in report["limitations"])
    out = case["options"]["out"]
    assert {path.name for path in out.iterdir()} == {"report.json", "report.json.pending"}
    assert json.loads((out / "report.json").read_bytes()) == report
    assert (out / "report.json.pending").read_bytes() == (out / "report.json").read_bytes()


@pytest.mark.parametrize("value,expected", GROUP_CASES)
def test_three_full_field_matches_and_unresolved_group(value, expected):
    assert rs.normal_group_shape(value) == expected


@pytest.mark.parametrize("quote,expected", [('"', JSON_SINGLETON), ("'", PY_SINGLETON)])
@pytest.mark.parametrize("left,right", product(("", " ", "\t", "\r", "\n", " \t\r\n"), repeat=2))
def test_only_ascii_inner_bracket_whitespace_matches_after_csv(quote, expected, left, right):
    value = f"[{left}{quote}Normal{quote}{right}]"
    assert rs.normal_group_shape(value) == expected
    counts, total = shared_counts([row(label="", sentence="", group=value)])
    assert counts == {("EMPTY_TEXT", "EMPTY_TEXT", expected, UNBOUND): 1} and total == 1


@pytest.mark.parametrize("value", ["Normal", '["Normal"]', "['Normal']"])
@pytest.mark.parametrize("padding", [" ", "\t", "\r", "\n", "\r\n", "\u00a0"])
@pytest.mark.parametrize("side", ["left", "right", "both"])
def test_outer_whitespace_is_inside_csv_field_and_never_trimmed(value, padding, side):
    value = (padding if side != "right" else "") + value + (padding if side != "left" else "")
    assert rs.normal_group_shape(value) == UNRESOLVED
    assert shared_counts([row(label="", sentence="", group=value)]) == (
        {("EMPTY_TEXT", "EMPTY_TEXT", UNRESOLVED, UNBOUND): 1}, 1,
    )


@pytest.mark.parametrize("quote", ['"', "'"])
@pytest.mark.parametrize("whitespace", ["\v", "\f", "\u00a0", "\u2003", "\u200b", "\ufeff", "\u2028", "\u2029"])
@pytest.mark.parametrize("side", ["left", "right", "both"])
def test_unicode_and_nonpermitted_inner_whitespace_stays_unresolved(quote, whitespace, side):
    left = whitespace if side != "right" else ""
    right = whitespace if side != "left" else ""
    value = f"[{left}{quote}Normal{quote}{right}]"
    assert rs.normal_group_shape(value) == UNRESOLVED
    assert shared_counts([row(label="", sentence="", group=value)]) == (
        {("EMPTY_TEXT", "EMPTY_TEXT", UNRESOLVED, UNBOUND): 1}, 1,
    )


@pytest.mark.parametrize("value", [
    "", " ", "[]", "[Normal]", "[ Normal ]", '"Normal"', "'Normal'", "normal", "NORMAL", "Normality",
    '["normal"]', "['NORMAL']", "Ｎｏｒｍａｌ", "Nоrmal", "Norma\u0301l", "Normal\x00", "\ufeffNormal",
    '[" Normal"]', '["Normal "]', "['Nor\tmal']", '["Normal",]', '["Normal","Other"]',
    '["Other", "Normal"]', '["Normal","Normal"]', "['Normal', 'Normal']", '["Normal\']',
    '("Normal",)', '{"Normal"}', '{"group":"Normal"}', '["Normal"', '"Normal"]', '["Normal"][]',
    'prefix["Normal"]', '["Normal"]suffix', '[["Normal"]]', '["Normal"]\n["Normal"]',
    r'\u004eormal', r'\x4eormal', r'["\u004eormal"]', r'["\x4eormal"]',
    r'[\t"Normal"]', r'["Normal"\r\n]', r'[\"Normal\"]', r'["Nor\nmal"]',
])
def test_case_unicode_escapes_mixed_and_malformed_fields_are_not_decoded(value):
    assert rs.normal_group_shape(value) == UNRESOLVED
    assert shared_counts([row(label="", sentence="", group=value)])[0] == {
        ("EMPTY_TEXT", "EMPTY_TEXT", UNRESOLVED, UNBOUND): 1,
    }


@pytest.mark.parametrize("value", [None, True, 1, [], {}, b"Normal"])
def test_group_requires_a_csv_string(value):
    with pytest.raises(rs.ReleaseStructureError, match="^STRUCTURE_NORMAL_TEXT_REQUIRED$"):
        rs.normal_group_shape(value)


@pytest.mark.parametrize("column", [name for name in COLUMNS if name != "label_group"])
@pytest.mark.parametrize("value", ["Normal", '["Normal"]', "['Normal']"])
def test_normal_in_another_field_does_not_classify_group_or_boxes(column, value):
    values = row(label="", sentence="", group="GENERATED_PRIVATE_UNMATCHED")
    values[COLUMNS.index(column)] = value
    label = ("BRACKETED_OTHER_TEXT_NOT_DECODED" if value.startswith("[") else "OTHER_TEXT_NOT_DECODED") if column == "label" else "EMPTY_TEXT"
    sentence = "NONEMPTY_TEXT" if column == "sentence_en" else "EMPTY_TEXT"
    assert shared_counts([values]) == ({(label, sentence, UNRESOLVED, UNBOUND): 1}, 1)


def test_pure_counter_never_accesses_unselected_or_box_values():
    class SelectedOnlyRow:
        def __getitem__(self, index):
            assert index in (2, 3, 4), "No ID, split, Spanish or box cell may be interpreted"
            return {2: "null", 3: "", 4: "Normal"}[index]

    positions = {"labels": 2, "sentences": 3, "groups": 4, "boxes": None}
    assert rs._normal_counts([SelectedOnlyRow()], positions) == (
        {("EXACT_NULL_SPELLING", "EMPTY_TEXT", SCALAR, UNBOUND): 1}, 1,
    )


@pytest.mark.parametrize("sentence", ["null", "None", "nan", "NaN", "No finding", "[]"])
def test_english_dimension_is_presence_only(sentence):
    assert shared_counts([row(label="", sentence=sentence, group="Normal")]) == (
        {("EMPTY_TEXT", "NONEMPTY_TEXT", SCALAR, UNBOUND): 1}, 1,
    )


@pytest.mark.parametrize("terminator", ["\n", "\r\n"])
@pytest.mark.parametrize("quoting", [csv.QUOTE_MINIMAL, csv.QUOTE_ALL])
def test_csv_framing_quotes_are_distinct_from_quotes_in_values(terminator, quoting):
    values = [row(label="", sentence='GENERATED_PRIVATE, "quoted"', group=value) for value in (
        "Normal", '"Normal"', '["Normal"]', "['Normal']",
    )]
    assert shared_counts(values, terminator=terminator, quoting=quoting) == (
        {("EMPTY_TEXT", "NONEMPTY_TEXT", outcome, UNBOUND): 1 for outcome in (
            SCALAR, UNRESOLVED, JSON_SINGLETON, PY_SINGLETON,
        )}, 4,
    )


def test_constructed_108_cells_duplicates_and_row_order_are_whole_table_counts(tmp_path, monkeypatch, generated_io, capsys):
    rows, expected = [], {}
    splits = ("train", "validation_select", "validation_gate", "test", "rsna", "mimic", "GENERATED_PRIVATE_UNKNOWN")
    for ordinal, (group, label, sentence) in enumerate(product(GROUP_CASES, LABEL_CASES, SENTENCE_CASES)):
        rows.append(row(label[0], sentence[0], group[0], generated_id=f"GENERATED_PRIVATE_ID_{ordinal}",
                        generated_split=splits[ordinal % len(splits)]))
        expected[(label[1], sentence[1], group[1], UNBOUND)] = 1
    assert len(expected) == 108
    rows += [list(rows[0]), list(rows[-1]), list(rows[0])]
    expected[("EMPTY_TEXT", "EMPTY_TEXT", SCALAR, UNBOUND)] = 3
    expected[("EXACT_NAN_MIXED_SPELLING", "NONEMPTY_TEXT", UNRESOLVED, UNBOUND)] = 2
    assert shared_counts(rows) == shared_counts(list(reversed(rows))) == (expected, 111)
    case = generated_case(tmp_path, list(reversed(rows)))
    simulate_generated_profile(monkeypatch, case)
    code, original = FakeCode(), case["source"].read_bytes()
    report = inspect(case, code=code)
    assert_report(case, report, expected)
    assert code.checks == 5 and report["code_execution"] == code.record()
    assert case["source"].read_bytes() == original
    assert_private_outputs(case, capsys)


@pytest.mark.parametrize("count", [1, 17])
def test_sparse_report_declares_every_fixed_dimension(tmp_path, monkeypatch, generated_io, capsys, count):
    case = generated_case(tmp_path, [row(label="null", sentence="", group="Normal")] * count)
    simulate_generated_profile(monkeypatch, case)
    report = inspect(case)
    assert_report(case, report, {("EXACT_NULL_SPELLING", "EMPTY_TEXT", SCALAR, UNBOUND): count})
    assert_private_outputs(case, capsys)


def test_header_only_is_empty_below_authorization_but_not_the_required_record_profile(tmp_path, monkeypatch, generated_io):
    assert shared_counts([]) == (Counter(), 0)
    case = generated_case(tmp_path, [])
    simulate_generated_profile(monkeypatch, case, records=1)
    with pytest.raises(rs.ReleaseStructureError, match="^STRUCTURE_NORMAL_RECORD_COUNT_REFUSED$"):
        inspect(case)
    assert_incomplete(case, "STRUCTURE_NORMAL_RECORD_COUNT_REFUSED")


def test_record_and_cell_caps_refuse_without_truncating(monkeypatch):
    monkeypatch.setattr(rs, "MAX_ROWS", 2)
    assert shared_counts([row(), row()])[1] == 2
    with pytest.raises(rs.ReleaseStructureError, match="^STRUCTURE_TABLE_LIMIT$"):
        shared_counts([row()] * 3)
    # A reduced test-local cap reaches the independent cell-limit guard.
    monkeypatch.setattr(rs, "NORMAL_CELL_LIMIT", 1)
    with pytest.raises(rs.ReleaseStructureError, match="^STRUCTURE_PATTERN_LIMIT$"):
        shared_counts([row(group="Normal"), row(group="[]")])


def test_field_character_boundary_and_shared_csv_limit_restoration(monkeypatch):
    previous = csv.field_size_limit()
    monkeypatch.setattr(rs, "MAX_FIELD", 64)
    assert shared_counts([row(label="x" * 64)])[1] == 1
    with pytest.raises(csv.Error, match="field larger than field limit"):
        shared_counts([row(label="x" * 65)])
    assert csv.field_size_limit() == previous


@pytest.mark.parametrize("overflow", [False, True])
def test_shared_decoded_row_byte_limit_exact_boundary(overflow):
    values = [""] * len(COLUMNS)
    values[0] = "x" * 1_048_576
    values[1] = "y" * 1_048_576
    values[5] = "z" if overflow else ""
    if overflow:
        with pytest.raises(rs.ReleaseStructureError, match="^STRUCTURE_ROW_LIMIT$"):
            shared_counts([values])
    else:
        assert shared_counts([values]) == ({("EMPTY_TEXT", "EMPTY_TEXT", UNRESOLVED, UNBOUND): 1}, 1)


@pytest.mark.parametrize("limit", ["MAX_ARCHIVE", "MAX_MEMBER", "MAX_HEADER"])
@pytest.mark.parametrize("overflow", [False, True])
def test_generated_transport_limits_at_and_beyond_boundary(tmp_path, monkeypatch, generated_io, limit, overflow):
    case = generated_case(tmp_path)
    simulate_generated_profile(monkeypatch, case)
    size = {"MAX_ARCHIVE": case["source"].stat().st_size, "MAX_MEMBER": len(case["payload"]), "MAX_HEADER": len(HEADER)}[limit]
    monkeypatch.setattr(rs, limit, size - int(overflow))
    if not overflow:
        assert inspect(case)["total_rows"] == 1
        return
    reason = {"MAX_ARCHIVE": "STRUCTURE_ARCHIVE_LIMIT", "MAX_MEMBER": "STRUCTURE_ZIP_MEMBER_REFUSED", "MAX_HEADER": "STRUCTURE_HEADER_LIMIT"}[limit]
    with pytest.raises(rs.ReleaseStructureError, match=f"^{reason}$"):
        inspect(case)
    if limit == "MAX_ARCHIVE":
        assert not case["options"]["out"].exists()
    else:
        assert_incomplete(case, reason)


def test_public_profile_values_remain_exact_reference_metadata():
    assert rs.NORMAL_RECEIPT_PIN == PUBLIC_RECEIPT_PIN and rs.NORMAL_BINDING_PIN == PUBLIC_BINDING_PIN
    assert rs.NORMAL_RECEIPT == PUBLIC_RECEIPT and rs.NORMAL_HEADER == PUBLIC_HEADER
    assert rs.NORMAL_MEMBER_NAME_PIN == "3661c29b576182c26b9ed47fbd8dd11ea52eb2fc595343c6c05f1ba5afdb0f52"
    assert rs.NORMAL_MEMBER_BYTES == 2_888_674 and rs.NORMAL_RECORDS == 8787
    assert tuple(rs.NORMAL_GROUP_SHAPES) == (SCALAR, JSON_SINGLETON, PY_SINGLETON, UNRESOLVED)
    assert rs.NORMAL_CELL_LIMIT == 108


def public_metadata_only_call(tmp_path, monkeypatch, receipt, binding, **overrides):
    """Loader stubs isolate public metadata checks; no physical source is made."""
    def load(path, pin):
        if Path(path).name == "public_reference_receipt.json":
            assert pin == PUBLIC_RECEIPT_PIN
            return copy.deepcopy(receipt)
        assert Path(path).name == "public_reference_binding.json" and pin == PUBLIC_BINDING_PIN
        return copy.deepcopy(binding)

    monkeypatch.setattr(rs, "_load_metadata", load)
    monkeypatch.setattr(rs, "capture_source", forbidden)
    monkeypatch.setattr(rs, "normal_group_shape", forbidden)
    options = {
        'mode': MODE,
        'source_receipt': tmp_path / "public_reference_receipt.json",
        'source_receipt_sha256': PUBLIC_RECEIPT_PIN,
        'structure_binding': tmp_path / "public_reference_binding.json",
        'structure_binding_sha256': PUBLIC_BINDING_PIN,
        'data_root': tmp_path / "no_source",
        'out': tmp_path / "aggregate_report",
        'code_execution': FakeCode(),
    }
    options.update(overrides)
    return rs.inspect_release_structure(**options)


@pytest.mark.parametrize("key", ["source_receipt_sha256", "structure_binding_sha256"])
def test_each_fixed_metadata_pin_refuses_before_any_load(tmp_path, monkeypatch, key):
    monkeypatch.setattr(rs, "_load_metadata", forbidden)
    options = {
        'mode': MODE,
        'source_receipt': tmp_path / "absent_receipt",
        'source_receipt_sha256': PUBLIC_RECEIPT_PIN,
        'structure_binding': tmp_path / "absent_binding",
        'structure_binding_sha256': PUBLIC_BINDING_PIN,
        'data_root': tmp_path / "no_source",
        'out': tmp_path / "aggregate_report",
        'code_execution': FakeCode(),
    }
    options[key] = "0" * 64
    with pytest.raises(rs.ReleaseStructureError, match="^STRUCTURE_NORMAL_METADATA_PIN_REFUSED$"):
        rs.inspect_release_structure(**options)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("key,value,reason", [
    ("bytes", 590518, "STRUCTURE_NORMAL_SOURCE_PROFILE_REFUSED"),
    ("sha256", "1" * 64, "STRUCTURE_NORMAL_SOURCE_PROFILE_REFUSED"),
    ("inventory_sha256", "2" * 64, "STRUCTURE_NORMAL_SOURCE_PROFILE_REFUSED"),
    ("zip_member", MEMBER, "STRUCTURE_NORMAL_SOURCE_PROFILE_REFUSED"),
    ("schema", "invented/1", "STRUCTURE_SOURCE_RECEIPT_REFUSED"),
    ("relative_path", "alternate.csv.zip", "STRUCTURE_SOURCE_RECEIPT_REFUSED"),
])
def test_receipt_content_independently_refuses_before_source(tmp_path, monkeypatch, key, value, reason):
    receipt = copy.deepcopy(PUBLIC_RECEIPT)
    receipt[key] = value
    with pytest.raises(rs.ReleaseStructureError, match=f"^{reason}$"):
        public_metadata_only_call(tmp_path, monkeypatch, receipt, PUBLIC_BINDING)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("key,value", [
    ("source_sha256", "1" * 64), ("header_sha256", "2" * 64), ("schema", "invented/1"),
    ("caller_approval", PRIVATE),
])
def test_binding_content_refuses_with_receipt_and_roles_intact(tmp_path, monkeypatch, key, value):
    binding = copy.deepcopy(PUBLIC_BINDING)
    binding[key] = value
    with pytest.raises(rs.ReleaseStructureError, match="^STRUCTURE_BINDING_REFUSED$"):
        public_metadata_only_call(tmp_path, monkeypatch, PUBLIC_RECEIPT, binding)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("role,change", [
    (role, change) for role, change in product(
        ("labels", "sentences", "groups", "boxes"), ("missing", "null", "case", "padding", "reuse"),
    ) if (role, change) != ("boxes", "null")
])
def test_exact_roles_refuse_independently_with_fixed_pins_and_source(tmp_path, monkeypatch, role, change):
    binding = copy.deepcopy(PUBLIC_BINDING)
    roles = binding["roles"]
    if change == "missing":
        roles.pop(role)
    elif change == "null":
        roles[role] = None
    elif change == "case":
        roles[role] = str(roles[role]).upper()
    elif change == "padding":
        roles[role] = str(roles[role]) + " "
    else:
        roles[role] = "sentence_en" if role != "sentences" else "label"
    with pytest.raises(rs.ReleaseStructureError, match="^STRUCTURE_NORMAL_ROLE_PROFILE_REFUSED$"):
        public_metadata_only_call(tmp_path, monkeypatch, PUBLIC_RECEIPT, binding)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("role,column", [
    ("sentences", "sentence_es"), ("boxes", "boxes_count"), ("boxes", "extra_boxes_count"),
    ("boxes", "locations"), ("unknown_role", "label"),
])
def test_spanish_box_and_extra_roles_are_not_inferred(tmp_path, monkeypatch, role, column):
    binding = copy.deepcopy(PUBLIC_BINDING)
    binding["roles"][role] = column
    with pytest.raises(rs.ReleaseStructureError, match="^STRUCTURE_NORMAL_ROLE_PROFILE_REFUSED$"):
        public_metadata_only_call(tmp_path, monkeypatch, PUBLIC_RECEIPT, binding)


@pytest.mark.parametrize("empty", [False, True])
def test_unmodified_actual_guard_rejects_a_fully_self_pinned_generated_source(tmp_path, monkeypatch, empty):
    case = generated_case(tmp_path, [] if empty else [row()])
    assert case["receipt"]["sha256"] == digest(case["source"].read_bytes())
    assert case["binding"]["source_sha256"] == case["receipt"]["sha256"]
    monkeypatch.setattr(rs, "_load_metadata", forbidden)
    monkeypatch.setattr(rs, "capture_source", forbidden)
    with pytest.raises(rs.ReleaseStructureError, match="^STRUCTURE_NORMAL_METADATA_PIN_REFUSED$"):
        inspect(case)
    assert not case["options"]["out"].exists()
    # Even bypassing just the earlier pin check in a unit-level control does
    # not make these exact-role, self-consistent metadata the actual profile.
    with pytest.raises(rs.ReleaseStructureError, match="^STRUCTURE_NORMAL_SOURCE_PROFILE_REFUSED$"):
        rs._normal_metadata_profile(case["receipt"], case["binding"])


@pytest.mark.parametrize("option", ["source_receipt", "structure_binding"])
def test_loaded_generated_metadata_still_requires_its_actual_bytes_pin(tmp_path, monkeypatch, option):
    case = generated_case(tmp_path)
    simulate_generated_profile(monkeypatch, case)
    case["options"][option].write_bytes(b"{}\n")
    monkeypatch.setattr(rs, "capture_source", forbidden)
    with pytest.raises(rs.ReleaseStructureError, match="^STRUCTURE_METADATA_PIN_MISMATCH$"):
        inspect(case)
    assert not case["options"]["out"].exists()


@pytest.mark.parametrize("change,reason", [
    ("bytes", "STRUCTURE_SOURCE_PIN_MISMATCH"), ("size", "STRUCTURE_SOURCE_IDENTITY_REFUSED"),
])
def test_generated_source_is_measured_against_receipt_before_classification(
    tmp_path, monkeypatch, generated_io, change, reason,
):
    case = generated_case(tmp_path)
    simulate_generated_profile(monkeypatch, case)
    raw = case["source"].read_bytes()
    changed = b"!" + raw[1:] if change == "bytes" else raw + b"!"
    case["source"].write_bytes(changed)
    monkeypatch.setattr(rs, "_archive_report", forbidden)
    with pytest.raises(rs.ReleaseStructureError, match=f"^{reason}$"):
        inspect(case)
    assert case["source"].read_bytes() == changed
    assert_incomplete(case, reason)


def test_normal_reader_reports_observations_from_capture_instead_of_echoing_receipt(monkeypatch):
    # This isolated transport-interface control supplies no physical source and
    # invokes no profile guard. Distinct invented observations catch pin echoes.
    code = FakeCode()
    receipt = {"bytes": 40, "sha256": digest(b"invented receipt"), "inventory_sha256": digest(b"invented inventory")}
    captured = SimpleNamespace(raw=b"invented captured bytes", before={"bytes": 23, "sha256": digest(b"invented before")}, after=None)
    seen = []

    @contextmanager
    def capture(path, expected, *, code_check):
        assert expected is receipt and code_check == code.require_unchanged
        seen.append(path)
        code_check()
        try:
            yield captured
        finally:
            captured.after = {"bytes": 23, "sha256": digest(b"invented after")}
            code_check()

    def archive(raw, mode, expected, binding):
        assert raw == captured.raw and mode == MODE and expected is receipt and binding == {"generated": True}
        return {}

    monkeypatch.setattr(rs, "capture_source", capture)
    monkeypatch.setattr(rs, "_archive_report", archive)
    assert rs._read_normal_source(Path("generated_not_opened"), receipt, {"generated": True}, code) == {
        "source": {"bytes": 23, "sha256_before": digest(b"invented before"), "sha256_after": digest(b"invented after"),
                   "inventory_sha256": receipt["inventory_sha256"]},
    }
    assert seen == [Path("generated_not_opened")] and code.checks == 2


@pytest.mark.parametrize("change", ["name", "bytes"])
def test_member_guard_is_reached_with_generated_surrounding_profile(tmp_path, monkeypatch, generated_io, change):
    case = generated_case(tmp_path)
    simulate_generated_profile(monkeypatch, case)
    if change == "name":
        monkeypatch.setattr(rs, "NORMAL_MEMBER_NAME_PIN", digest(b"a different generated member"))
    else:
        monkeypatch.setattr(rs, "NORMAL_MEMBER_BYTES", len(case["payload"]) + 1)
    monkeypatch.setattr(rs, "table_rows", forbidden)
    with pytest.raises(rs.ReleaseStructureError, match="^STRUCTURE_NORMAL_MEMBER_PROFILE_REFUSED$"):
        inspect(case)
    assert_incomplete(case, "STRUCTURE_NORMAL_MEMBER_PROFILE_REFUSED")


def test_unmodified_member_name_pin_refuses_invented_descriptor():
    member = SimpleNamespace(filename=MEMBER, file_size=2_888_674)
    with pytest.raises(rs.ReleaseStructureError, match="^STRUCTURE_NORMAL_MEMBER_PROFILE_REFUSED$"):
        rs._normal_archive_profile(member, copy.deepcopy(PUBLIC_HEADER))


@pytest.mark.parametrize("physical_header", [
    HEADER.replace(b"generated_id,generated_split", b"generated_split,generated_id"),
    HEADER.replace(b"\n", b"\r\n"), b"\xef\xbb\xbf" + HEADER,
    HEADER.replace(b"sentence_en", b"generated_english"), encode_rows([COLUMNS]),
])
def test_full_physical_header_guard_precedes_rows(tmp_path, monkeypatch, generated_io, physical_header):
    case = generated_case(tmp_path, physical_header=physical_header)
    simulate_generated_profile(monkeypatch, case)
    monkeypatch.setattr(rs, "table_rows", forbidden)
    with pytest.raises(rs.ReleaseStructureError, match="^STRUCTURE_NORMAL_HEADER_PROFILE_REFUSED$"):
        inspect(case)
    assert_incomplete(case, "STRUCTURE_NORMAL_HEADER_PROFILE_REFUSED")


@pytest.mark.parametrize("members,reason", [
    ([("../invented.csv", HEADER)], "STRUCTURE_ZIP_DIRECTORY_REFUSED"),
    ([("/invented.csv", HEADER)], "STRUCTURE_ZIP_DIRECTORY_REFUSED"),
    ([("invented\\table.csv", HEADER)], "STRUCTURE_ZIP_DIRECTORY_REFUSED"),
    ([(MEMBER, HEADER), ("extra.csv", HEADER)], "STRUCTURE_ZIP_MEMBER_AMBIGUOUS"),
    ([(MEMBER, HEADER), ("extra.txt", b"invented")], "STRUCTURE_ZIP_MEMBER_AMBIGUOUS"),
    ([("invented.txt", HEADER)], "STRUCTURE_MEMBER_BINDING_REFUSED"),
])
def test_normal_route_retains_safe_single_member_checks(tmp_path, monkeypatch, generated_io, members, reason):
    case = generated_case(tmp_path, members=members)
    simulate_generated_profile(monkeypatch, case)
    monkeypatch.setattr(rs, "normal_group_shape", forbidden)
    with pytest.raises(rs.ReleaseStructureError, match=f"^{reason}$"):
        inspect(case)
    assert_incomplete(case, reason)


@pytest.mark.parametrize("failure", ["width", "csv", "utf8", "crc"])
def test_late_transport_failure_never_publishes_partial_counts(tmp_path, monkeypatch, generated_io, capsys, failure):
    rows = [row(generated_id=f"GENERATED_PRIVATE_EARLY_{index}", generated_split="test") for index in range(180)]
    tail = {"width": encode_rows([[PRIVATE, "mimic", "too", "few"]]),
            "csv": b'"' + PRIVATE.encode() + b',validation_gate,unterminated\n',
            "utf8": b'"' + PRIVATE.encode() + b'\xff"\n', "crc": b""}[failure]
    case = generated_case(tmp_path, rows, body=encode_rows(rows) + tail)
    if failure == "crc":
        raw = bytearray(case["source"].read_bytes())
        offset = raw.rfind(b"GENERATED_PRIVATE_EARLY_179")
        assert offset >= 0
        raw[offset] ^= 1  # Stored member data only; leave the declared CRC intact.
        case["source"].write_bytes(raw)
        repin_generated(case)
    simulate_generated_profile(monkeypatch, case)
    original, classifier, observed = case["source"].read_bytes(), rs.normal_group_shape, []

    def observe(value):
        observed.append(1)
        return classifier(value)

    monkeypatch.setattr(rs, "normal_group_shape", observe)
    code = FakeCode()
    reason = "STRUCTURE_ROW_WIDTH_REFUSED" if failure == "width" else "STRUCTURE_PRIVATE_INPUT_REFUSED"
    previous = csv.field_size_limit()
    with pytest.raises(rs.ReleaseStructureError, match=f"^{reason}$") as error:
        inspect(case, code=code)
    assert observed and len(observed) <= len(rows)
    assert code.checks == 3 and csv.field_size_limit() == previous
    assert case["source"].read_bytes() == original
    assert_incomplete(case, reason)
    assert_private_outputs(case, capsys, error.value)


@pytest.mark.parametrize("mutation", ["in_place", "replace_path"])
@pytest.mark.parametrize("parser_error", [False, True])
def test_source_and_code_rechecks_on_success_and_parser_failure_unwind(
    tmp_path, monkeypatch, generated_io, capsys, mutation, parser_error,
):
    rows = [row()]
    body = encode_rows(rows) + (encode_rows([[PRIVATE, "validation_gate", "short"]]) if parser_error else b"")
    case = generated_case(tmp_path, rows, body=body)
    simulate_generated_profile(monkeypatch, case)
    original, parse, parser_reasons = case["source"].read_bytes(), rs._archive_report, []
    changed = b"!" + original[1:]

    def mutate(raw, mode, receipt, binding):
        if mutation == "in_place":
            case["source"].write_bytes(changed)
        else:
            replacement = tmp_path / "generated_replacement.zip"
            replacement.write_bytes(changed)
            os.replace(replacement, case["source"])
        try:
            return parse(raw, mode, receipt, binding)
        except rs.ReleaseStructureError as error:
            parser_reasons.append(str(error))
            raise

    monkeypatch.setattr(rs, "_archive_report", mutate)
    code = FakeCode()
    with pytest.raises(rs.ReleaseStructureError, match="^STRUCTURE_SOURCE_DRIFT$") as error:
        inspect(case, code=code)
    assert code.checks == 3  # Independent code observation still runs when the source recheck refuses.
    assert parser_reasons == (["STRUCTURE_ROW_WIDTH_REFUSED"] if parser_error else [])
    assert case["source"].read_bytes() == changed
    assert_incomplete(case, "STRUCTURE_SOURCE_DRIFT")
    assert_private_outputs(case, capsys, error.value)


@pytest.mark.parametrize("fail_at", [1, 2, 3, 4, 5])
def test_each_code_check_refuses_and_retains_incomplete_bytes(tmp_path, monkeypatch, generated_io, capsys, fail_at):
    case = generated_case(tmp_path)
    simulate_generated_profile(monkeypatch, case)
    original, code = case["source"].read_bytes(), FakeCode(fail_at=fail_at)
    reason = "STRUCTURE_SOURCE_DRIFT" if fail_at == 3 else "STRUCTURE_PRIVATE_INPUT_REFUSED"
    with pytest.raises(rs.ReleaseStructureError, match=f"^{reason}$") as error:
        inspect(case, code=code)
    assert code.checks == fail_at and case["source"].read_bytes() == original
    if fail_at == 1:
        assert not case["options"]["out"].exists()
    else:
        assert_incomplete(case, reason, pending=fail_at == 5)
        out = case["options"]["out"]
        if fail_at == 5:
            assert json.loads((out / "report.json.pending").read_bytes())["schema"] == "cxr_audit.release_normal_token_diagnostics/1"
        retained = {path.name: path.read_bytes() for path in out.iterdir()}
        with pytest.raises(rs.ReleaseStructureError, match="^STRUCTURE_OUTPUT_EXISTS$"):
            inspect(case)
        assert {path.name: path.read_bytes() for path in out.iterdir()} == retained
    assert_private_outputs(case, capsys, error.value)


def test_code_drift_on_parser_failure_unwind_is_observed(tmp_path, monkeypatch, generated_io, capsys):
    case = generated_case(tmp_path, body=encode_rows([row(), [PRIVATE, "test", "short"]]))
    simulate_generated_profile(monkeypatch, case)
    code = FakeCode(fail_at=3)
    with pytest.raises(rs.ReleaseStructureError, match="^STRUCTURE_SOURCE_DRIFT$") as error:
        inspect(case, code=code)
    assert code.checks == 3
    assert_incomplete(case, "STRUCTURE_SOURCE_DRIFT")
    assert_private_outputs(case, capsys, error.value)


@pytest.mark.parametrize("where", ["metadata", "parser", "publication"])
def test_native_exception_text_is_private_at_each_boundary(tmp_path, monkeypatch, generated_io, capsys, where):
    case = generated_case(tmp_path)
    simulate_generated_profile(monkeypatch, case)

    def native_failure(*args, **kwargs):
        raise OSError(PRIVATE + ": " + str(case["source"]))

    owner, name = (rs.os, "link") if where == "publication" else (rs, "_load_metadata" if where == "metadata" else "_archive_report")
    monkeypatch.setattr(owner, name, native_failure)
    with pytest.raises(rs.ReleaseStructureError, match="^STRUCTURE_PRIVATE_INPUT_REFUSED$") as error:
        inspect(case)
    assert error.value.__suppress_context__ is True
    if where == "metadata":
        assert not case["options"]["out"].exists()
    else:
        assert_incomplete(case, "STRUCTURE_PRIVATE_INPUT_REFUSED", pending=where == "publication")
    assert_private_outputs(case, capsys, error.value)


@pytest.mark.parametrize("where", ["source", "header", "census", "code"])
@pytest.mark.parametrize("style", ["native_text", "code_shaped"])
def test_fixed_looking_private_exception_cannot_escape_the_reason_allowlist(tmp_path, monkeypatch, generated_io, capsys, where, style):
    case = generated_case(tmp_path)
    simulate_generated_profile(monkeypatch, case)

    def private_failure(*args, **kwargs):
        message = "STRUCTURE_PRIVATE_INPUT_REFUSED: " + PRIVATE if style == "native_text" else "STRUCTURE_" + PRIVATE
        raise rs.ReleaseStructureError(message)

    if where == "code":
        code = FakeCode()
        monkeypatch.setattr(code, "require_unchanged", private_failure)
    else:
        code = None
        monkeypatch.setattr(rs, {"source": "_readonly_container_source", "header": "_header", "census": "_normal_counts"}[where], private_failure)
    with pytest.raises(rs.ReleaseStructureError, match="^STRUCTURE_PRIVATE_INPUT_REFUSED$") as error:
        inspect(case, code=code)
    assert_private_outputs(case, capsys, error.value)


def test_normal_mode_still_requires_real_readonly_container_guard(tmp_path, monkeypatch):
    # No generated_io: metadata is simulated, the platform/storage guard is real.
    case = generated_case(tmp_path)
    simulate_generated_profile(monkeypatch, case)
    reason = "STRUCTURE_READONLY_SOURCE_REQUIRED" if rs.sys.platform == "linux" and Path("/.dockerenv").is_file() else "STRUCTURE_PINNED_CONTAINER_REQUIRED"
    with pytest.raises(rs.ReleaseStructureError, match=f"^{reason}$"):
        inspect(case)
    assert_incomplete(case, reason)


@pytest.mark.parametrize("component", ["train", "validation_select", "validation_gate", "test", "rsna", "mimic", "sealed"])
def test_partition_destination_refuses_before_even_metadata_pins(tmp_path, monkeypatch, component):
    monkeypatch.setattr(rs, "_load_metadata", forbidden)
    with pytest.raises(rs.ReleaseStructureError, match="^STRUCTURE_PARTITIONED_OUTPUT_REFUSED$"):
        rs.inspect_release_structure(mode=MODE, source_receipt=tmp_path / "none", source_receipt_sha256="0" * 64,
                                     structure_binding=tmp_path / "none_binding", structure_binding_sha256="1" * 64,
                                     data_root=tmp_path / "none_source", out=tmp_path / component / "aggregate_report",
                                     code_execution=FakeCode())
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("relation", ["same", "inside", "ancestor"])
def test_normal_input_output_overlap_refuses_before_metadata(tmp_path, monkeypatch, relation):
    root = tmp_path / "none_source"
    out = {"same": root, "inside": root / "aggregate_report", "ancestor": tmp_path}[relation]
    monkeypatch.setattr(rs, "_load_metadata", forbidden)
    with pytest.raises(rs.ReleaseStructureError, match="^STRUCTURE_INPUT_OUTPUT_OVERLAP$"):
        rs.inspect_release_structure(mode=MODE, source_receipt=tmp_path / "none", source_receipt_sha256="0" * 64,
                                     structure_binding=tmp_path / "none_binding", structure_binding_sha256="1" * 64,
                                     data_root=root, out=out, code_execution=FakeCode())
    assert not list(tmp_path.iterdir())


def test_existing_output_is_never_overwritten(tmp_path, monkeypatch):
    case = generated_case(tmp_path)
    out = case["options"]["out"]
    out.mkdir()
    (out / "report.json").write_bytes(b"GENERATED_OTHER_WRITER")
    monkeypatch.setattr(rs, "_load_metadata", forbidden)
    with pytest.raises(rs.ReleaseStructureError, match="^STRUCTURE_OUTPUT_EXISTS$"):
        inspect(case)
    assert {path.name: path.read_bytes() for path in out.iterdir()} == {"report.json": b"GENERATED_OTHER_WRITER"}


def test_publication_race_retains_other_writer_pending_and_failure(tmp_path, monkeypatch, generated_io, capsys):
    case = generated_case(tmp_path)
    simulate_generated_profile(monkeypatch, case)
    link = os.link

    def race(source, destination, **kwargs):
        Path(destination).write_bytes(b"GENERATED_OTHER_WRITER")
        return link(source, destination, **kwargs)

    monkeypatch.setattr(rs.os, "link", race)
    with pytest.raises(rs.ReleaseStructureError, match="^STRUCTURE_PRIVATE_INPUT_REFUSED$") as error:
        inspect(case)
    out = case["options"]["out"]
    assert (out / "report.json").read_bytes() == b"GENERATED_OTHER_WRITER"
    assert json.loads((out / "report.json.pending").read_bytes())["accepted"] is False
    assert json.loads((out / "failure.json").read_bytes())["reason"] == "STRUCTURE_PRIVATE_INPUT_REFUSED"
    retained = {path.name: path.read_bytes() for path in out.iterdir()}
    with pytest.raises(rs.ReleaseStructureError, match="^STRUCTURE_OUTPUT_EXISTS$"):
        inspect(case)
    assert {path.name: path.read_bytes() for path in out.iterdir()} == retained
    assert_private_outputs(case, capsys, error.value)


def test_replaced_output_directory_is_not_written_as_the_owned_attempt(tmp_path, monkeypatch, generated_io):
    case = generated_case(tmp_path)
    simulate_generated_profile(monkeypatch, case)
    out, code = case["options"]["out"], FakeCode()
    retained = tmp_path / "generated_retained_attempt"
    check = code.require_unchanged

    def replace_output():
        check()
        if code.checks == 4:
            out.rename(retained)
            out.mkdir()
            (out / "other_writer").write_bytes(b"GENERATED_OTHER_WRITER")

    monkeypatch.setattr(code, "require_unchanged", replace_output)
    with pytest.raises(rs.ReleaseStructureError, match="^STRUCTURE_OUTPUT_DRIFT$"):
        inspect(case, code=code)
    assert retained.is_dir() and not list(retained.iterdir())
    assert {path.name: path.read_bytes() for path in out.iterdir()} == {"other_writer": b"GENERATED_OTHER_WRITER"}


@pytest.mark.parametrize("mode", ["header", "census", "literal-census"])
def test_legacy_modes_never_enter_normal_profile_or_classifier(tmp_path, monkeypatch, generated_io, mode):
    rows = [row(label="null", sentence="", group=value) for value in (
        "Normal", '["Normal"]', "['Normal']", "GENERATED_PRIVATE_COARSE", "[GENERATED_PRIVATE_COARSE]",
    )]
    case = generated_case(tmp_path, rows)
    monkeypatch.setattr(rs, "_normal_metadata_profile", forbidden)
    monkeypatch.setattr(rs, "_normal_archive_profile", forbidden)
    monkeypatch.setattr(rs, "_normal_counts", forbidden)
    monkeypatch.setattr(rs, "normal_group_shape", forbidden)
    if mode == "header":
        monkeypatch.setattr(rs, "table_rows", forbidden)
    report = inspect(case, mode=mode)
    assert report["schema"] == ("cxr_audit.release_literal_diagnostics/1" if mode == "literal-census" else "cxr_audit.release_structure_inspection/1")
    assert not {"m18_pi_final_sha256", "m18_question_packet_sha256", "normal_pattern_text_sha256"} & report.keys()
    assert not {"da9_scope_clarification_sha256", "primary_e2l_coverage"} & report.keys()
    assert report["negative_policy"] == "UNCHANGED_NORMAL_STUDY_AND_EXACT_WHITELIST_ONLY"
    if mode == "header":
        assert not {"total_rows", "patterns", "dimension_outcomes"} & report.keys()
        assert report["member_crc_checked"] is False
        return
    label = "EXACT_NULL_SPELLING" if mode == "literal-census" else "OTHER_TEXT_NOT_DECODED"
    assert {tuple(cell[key] for key in SHAPE_KEYS): cell["count"] for cell in report["patterns"]} == {
        (label, "EMPTY_TEXT", "OTHER_TEXT_NOT_DECODED", UNBOUND): 2,
        (label, "EMPTY_TEXT", "BRACKETED_OTHER_TEXT_NOT_DECODED", UNBOUND): 3,
    }
    assert report["total_rows"] == 5
    if mode == "literal-census":
        assert report["pattern_cell_limit"] == 135 and report["diagnostic_profile"] == "literal_spellings_v1"
    else:
        assert "diagnostic_profile" not in report


@pytest.mark.parametrize("key", ["S01", "cohort-build"])
def test_cli_new_choice_is_explicit_with_legacy_choices_intact(tmp_path, key):
    parser = cli.build_parser()
    assert parser.parse_args([key]).inspect_release_structure is None
    args = parser.parse_args([
        key, "--inspect-release-structure", MODE, "--run-id", "generated-normal-control",
        "--source-receipt", str(tmp_path / "receipt"), "--source-receipt-sha256", "a" * 64,
        "--structure-binding", str(tmp_path / "binding"), "--structure-binding-sha256", "b" * 64,
        "--data-root", str(tmp_path / "source"), "--out", str(tmp_path / "aggregate_report"),
    ])
    assert args.stage_id == "S01" and args.inspect_release_structure == MODE
    assert args.source_receipt == str(tmp_path / "receipt") and args.source_receipt_sha256 == "a" * 64
    assert args.structure_binding == str(tmp_path / "binding") and args.structure_binding_sha256 == "b" * 64
    assert args.data_root == str(tmp_path / "source") and args.out == str(tmp_path / "aggregate_report")
    for old in ("header", "census", "literal-census"):
        assert parser.parse_args([key, "--inspect-release-structure", old]).inspect_release_structure == old
    option = next(option for option in stages.get_stage("S01").options if option.name == "inspect-release-structure")
    assert option.choices == ("header", "census", "literal-census", MODE) and option.default is None
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("arguments", [["normal-token-census"], ["S01", "--inspect-release-structure", "normal"], ["S01", "--normal-token-census"]])
def test_cli_has_no_new_top_level_command_alias_or_bypass_flag(arguments, capsys):
    with pytest.raises(SystemExit) as error:
        cli.build_parser().parse_args(arguments)
    assert error.value.code == 2
    capsys.readouterr()


@pytest.mark.parametrize("missing", ["both", "path", "pin"])
def test_normal_binding_is_required_before_destination_or_source(tmp_path, monkeypatch, missing):
    monkeypatch.setattr(rs, "_destination", forbidden)
    monkeypatch.setattr(rs, "_load_metadata", forbidden)
    binding = {} if missing == "both" else ({"structure_binding": tmp_path / "binding"} if missing == "pin" else {"structure_binding_sha256": "b" * 64})
    with pytest.raises(rs.ReleaseStructureError, match="^STRUCTURE_BINDING_REQUIRED$"):
        rs.inspect_release_structure(mode=MODE, source_receipt=tmp_path / "receipt", source_receipt_sha256="a" * 64,
                                     data_root=tmp_path / "source", out=tmp_path / "aggregate_report",
                                     code_execution=FakeCode(), **binding)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("extra,reason", [
    ({"inspect_source_identity": "synthetic_fixture"}, "STRUCTURE_OPTIONS_REFUSED"),
    ({"inspect_identity_projection": "local_metadata"}, "STRUCTURE_OPTIONS_REFUSED"),
    ({"projection_case": "unbound_repeat"}, "STRUCTURE_OPTIONS_REFUSED"),
    ({"private_out": "generated-private"}, "STRUCTURE_OPTIONS_REFUSED"),
    ({"inspect_zip_header": "synthetic_fixture"}, "HEADER_GENERATED_ONLY_OPTIONS_REQUIRED"),
    ({"membership_witness": "synthetic_fixture"}, "N4_GENERATED_ONLY_OPTIONS_REQUIRED"),
    ({"schema_only": True}, "STRUCTURE_OPTIONS_REFUSED"),
    ({"run_root": "generated-run-root"}, "STRUCTURE_OPTIONS_REFUSED"),
    ({"unknown_option": True}, "STRUCTURE_OPTIONS_REFUSED"),
    ({"approval": "PI FINAL"}, "STRUCTURE_OPTIONS_REFUSED"),
])
def test_mixed_dispatch_keeps_typed_no_io_refusals(tmp_path, monkeypatch, extra, reason):
    from cxr_audit.data.membership_capture import MembershipCaptureError
    from cxr_audit.data.zip_header import HeaderError

    monkeypatch.setattr(padchest_gr, "require_clean_checkout", forbidden)
    monkeypatch.setattr(padchest_gr, "load_release", forbidden)
    monkeypatch.setattr(rs, "inspect_release_structure", forbidden)
    error_type = HeaderError if reason.startswith("HEADER_") else MembershipCaptureError if reason.startswith("N4_") else rs.ReleaseStructureError
    with pytest.raises(error_type, match=f"^{reason}$"):
        padchest_gr.cohort_build(run_id="generated-normal-control", inspect_release_structure=MODE,
                                source_receipt=tmp_path / "receipt", source_receipt_sha256="a" * 64,
                                structure_binding=tmp_path / "binding", structure_binding_sha256="b" * 64,
                                data_root=tmp_path / "source", out=tmp_path / "aggregate_report", **extra)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("missing", ["source_receipt", "source_receipt_sha256", "data_root", "out"])
def test_normal_dispatch_requires_existing_source_options_before_checkout(tmp_path, monkeypatch, missing):
    monkeypatch.setattr(padchest_gr, "require_clean_checkout", forbidden)
    monkeypatch.setattr(padchest_gr, "load_release", forbidden)
    monkeypatch.setattr(rs, "inspect_release_structure", forbidden)
    options = {
        'source_receipt': tmp_path / "receipt",
        'source_receipt_sha256': "a" * 64,
        'structure_binding': tmp_path / "binding",
        'structure_binding_sha256': "b" * 64,
        'data_root': tmp_path / "source",
        'out': tmp_path / "aggregate_report",
    }
    options.pop(missing)
    with pytest.raises(rs.ReleaseStructureError, match="^STRUCTURE_OPTIONS_REFUSED$"):
        padchest_gr.cohort_build(run_id="generated-normal-control", inspect_release_structure=MODE, **options)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("run_id", [None, "", "../generated", "generated\nprivate", " generated"])
def test_normal_dispatch_requires_safe_run_identifier_before_checkout(tmp_path, monkeypatch, run_id):
    monkeypatch.setattr(padchest_gr, "require_clean_checkout", forbidden)
    monkeypatch.setattr(rs, "inspect_release_structure", forbidden)
    with pytest.raises(rs.ReleaseStructureError, match="^STRUCTURE_SAFE_RUN_IDENTIFIER_REQUIRED$"):
        padchest_gr.cohort_build(run_id=run_id, inspect_release_structure=MODE,
                                source_receipt=tmp_path / "receipt", source_receipt_sha256="a" * 64,
                                data_root=tmp_path / "source", out=tmp_path / "aggregate_report")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("key", ["source_receipt", "source_receipt_sha256", "structure_binding", "structure_binding_sha256"])
def test_orphan_options_do_not_opt_in_to_diagnostics(tmp_path, monkeypatch, key):
    monkeypatch.setattr(padchest_gr, "require_clean_checkout", forbidden)
    monkeypatch.setattr(padchest_gr, "load_release", forbidden)
    monkeypatch.setattr(rs, "inspect_release_structure", forbidden)
    with pytest.raises(rs.ReleaseStructureError, match="^STRUCTURE_MODE_REQUIRED$"):
        padchest_gr.cohort_build(run_id="generated-normal-control", **{key: str(tmp_path / "none")})
    assert not list(tmp_path.iterdir())


def test_dispatch_passes_only_existing_hash_bound_interface(tmp_path, monkeypatch):
    seen, code = {}, FakeCode()
    monkeypatch.setattr(padchest_gr, "require_clean_checkout", lambda: {"commit": "c" * 40})

    def execution(**values):
        seen["execution"] = values
        return code

    def observe(**values):
        seen["inspection"] = values
        return {"status": "GENERATED_DISPATCH_ONLY", "accepted": False}

    monkeypatch.setattr(padchest_gr, "CodeExecution", execution)
    monkeypatch.setattr(rs, "inspect_release_structure", observe)
    monkeypatch.setattr(padchest_gr, "load_release", forbidden)
    options = {
        'source_receipt': tmp_path / "receipt",
        'source_receipt_sha256': "a" * 64,
        'structure_binding': tmp_path / "binding",
        'structure_binding_sha256': "b" * 64,
        'data_root': tmp_path / "source",
        'out': tmp_path / "aggregate_report",
    }
    assert padchest_gr.cohort_build(run_id="generated-normal-control", inspect_release_structure=MODE, **options) == {
        "status": "GENERATED_DISPATCH_ONLY", "accepted": False,
    }
    assert seen == {"execution": {"stage": "S01", "run_id": "generated-normal-control", "code_commit": "c" * 40},
                    "inspection": {"mode": MODE, "code_execution": code, **options}}
    assert not list(tmp_path.iterdir())
