"""Local S01 header/whole-table structural census under PI1857 M11-M13/M27.

This emits schema/aggregate metadata only. Lexical shapes are not a scientific
label decoder, negative-row rule, membership assignment or input acceptance.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import stat
import sys
import zipfile
from collections import Counter
from contextlib import contextmanager
from pathlib import Path, PurePosixPath

from cxr_audit.provenance.status import fsync_dir

PI_FINAL = "f2409804f97220f9e30603454284ddb8411ba8852a2ad241df46a6ad7b687992"
DA9_FINAL = "90086ebbcb1f0624bcf4ed18624d5b55e2cd74af359cc246ec1e458eb01e0cbd"
MAX_ARCHIVE = 67_108_864
MAX_MEMBER = 536_870_912
MAX_HEADER = 65_536
MAX_FIELD = 1_048_576
MAX_ROWS = 2_000_000
ROLES = ("labels", "sentences", "groups", "boxes")
LITERAL_ROLES = {"labels": "label", "sentences": "sentence_en", "groups": "label_group", "boxes": None}
LEXICAL_SHAPES = ("EMPTY_TEXT", "WHITESPACE_ONLY", "EMPTY_BRACKETS_TEXT",
                  "BRACKETED_OTHER_TEXT_NOT_DECODED", "OTHER_TEXT_NOT_DECODED")
LITERAL_SPELLINGS = {"null": "EXACT_NULL_SPELLING", "None": "EXACT_NONE_SPELLING",
                     "nan": "EXACT_NAN_LOWER_SPELLING", "NaN": "EXACT_NAN_MIXED_SPELLING"}
LITERAL_LABEL_SHAPES = (*LEXICAL_SHAPES, *LITERAL_SPELLINGS.values())
SENTENCE_PRESENCE = ("EMPTY_TEXT", "WHITESPACE_ONLY", "NONEMPTY_TEXT")
LITERAL_CELL_LIMIT = len(LITERAL_LABEL_SHAPES) * len(LEXICAL_SHAPES) * len(SENTENCE_PRESENCE)
NORMAL_GROUP_SHAPES = ("EXACT_NORMAL_SCALAR_TEXT", "EXACT_NORMAL_JSON_SINGLETON_TEXT",
                       "EXACT_NORMAL_PY_SINGLETON_TEXT", "OTHER_GROUP_TEXT_UNRESOLVED")
NORMAL_CELL_LIMIT = len(NORMAL_GROUP_SHAPES) * len(LITERAL_LABEL_SHAPES) * len(SENTENCE_PRESENCE)
NORMAL_PI_FINAL = "e4cdf3db039fd7ca553875a2d4662f5df2f8b19e1a5d4eddf9aa44a7efd59e2a"
NORMAL_D8_CLARIFICATION = "3d930e56f898d0a2d3bc7d0a3a01f1edadebbe0719b9130514b85cab36c5ec3b"
NORMAL_QUESTION_PACKET = "f7cccd62680b3a5469f891f856288f8be1227d5e8cb5e36a8b99aa9af19b3620"
NORMAL_PATTERN_TEXT_SHA256 = "bd774faa91a1f277dea07eeb3251803a87540f2472dc185aa20d713dd486e4d9"
NORMAL_RECEIPT_PIN = "2c62fd2bc583ab790a6d0d9c2d638221a6f4bc6ebccfaf3f93c08ff9094a6451"
NORMAL_BINDING_PIN = "b3c630c35d7e803ced30f295674bb5841a1838d2d1f256f5d65c0c59020ce299"
# Public physical metadata only. Keep the merged identity capture independent;
# this transport must not import its consumer or infer actual semantic domains.
NORMAL_RECEIPT = {"schema": "cxr_audit.release_structure_source/1", "relative_path": "master_table.csv.zip",
                  "bytes": 590517, "sha256": "3e1d27c603f7b89d36dec0b69d03b45714deb5e6aa866ba0e008987c2f40d9ba",
                  "inventory_sha256": "4fff05ce193c04393d42f75e7fc852e72893410a0f2f8883e0abd16efda542be", "zip_member": None}
NORMAL_HEADER = {"sha256": "5b33e06c30860721619f402b4579344a573a4bb707fa456210ad786f125aa8fc",
                 "columns": ["StudyID", "ImageID", "label", "boxes_count", "extra_boxes_count", "locations", "prior_study",
                             "progression_status", "prior_imageID", "sentence_en", "sentence_es", "study_is_benchmark",
                             "study_is_validation", "split", "PatientID", "patient_is_benchmark", "PatientBirth",
                             "PatientSex_DICOM", "StudyDate_DICOM", "StudyDate", "PatientAge", "label_group", "Year"],
                 "encoding": "utf-8", "bom": False, "terminator": "LF", "dialect": "excel_comma_doublequote", "bytes": 291}
NORMAL_MEMBER_NAME_PIN = "3661c29b576182c26b9ed47fbd8dd11ea52eb2fc595343c6c05f1ba5afdb0f52"
NORMAL_MEMBER_BYTES = 2_888_674
NORMAL_RECORDS = 8787
NORMAL_REFUSAL_CODES = frozenset({
    'STRUCTURE_ABSOLUTE_PATHS_REQUIRED',
    'STRUCTURE_ARCHIVE_LIMIT',
    'STRUCTURE_BINDING_REFUSED',
    'STRUCTURE_BINDING_REQUIRED',
    'STRUCTURE_COUNT_CONSERVATION_REFUSED',
    'STRUCTURE_CSV_DIALECT_AMBIGUOUS',
    'STRUCTURE_FIELD_UTF8_LIMIT',
    'STRUCTURE_HEADER_AMBIGUOUS',
    'STRUCTURE_HEADER_CHANGED',
    'STRUCTURE_HEADER_FRAMING_REFUSED',
    'STRUCTURE_HEADER_LIMIT',
    'STRUCTURE_INPUT_OUTPUT_OVERLAP',
    'STRUCTURE_LITERAL_ROLE_PROFILE_REFUSED',
    'STRUCTURE_LOGICAL_RECORD_LIMIT',
    'STRUCTURE_MEMBER_BINDING_REFUSED',
    'STRUCTURE_METADATA_DUPLICATE_KEY',
    'STRUCTURE_METADATA_KIND_OR_SIZE_REFUSED',
    'STRUCTURE_METADATA_NONFINITE',
    'STRUCTURE_METADATA_OBJECT_REQUIRED',
    'STRUCTURE_METADATA_PIN_MISMATCH',
    'STRUCTURE_METADATA_PIN_REQUIRED',
    'STRUCTURE_MODE_REFUSED',
    'STRUCTURE_NORMAL_HEADER_PROFILE_REFUSED',
    'STRUCTURE_NORMAL_MEMBER_PROFILE_REFUSED',
    'STRUCTURE_NORMAL_METADATA_PIN_REFUSED',
    'STRUCTURE_NORMAL_RECORD_COUNT_REFUSED',
    'STRUCTURE_NORMAL_ROLE_PROFILE_REFUSED',
    'STRUCTURE_NORMAL_SOURCE_PROFILE_REFUSED',
    'STRUCTURE_NORMAL_TEXT_REQUIRED',
    'STRUCTURE_OPTIONS_REFUSED',
    'STRUCTURE_OUTPUT_DRIFT',
    'STRUCTURE_OUTPUT_EXISTS',
    'STRUCTURE_OUTPUT_NAME_REFUSED',
    'STRUCTURE_OUTPUT_PARENT_REFUSED',
    'STRUCTURE_PARTITIONED_OUTPUT_REFUSED',
    'STRUCTURE_PATTERN_LIMIT',
    'STRUCTURE_PINNED_CONTAINER_REQUIRED',
    'STRUCTURE_PRIVATE_INPUT_REFUSED',
    'STRUCTURE_READONLY_SOURCE_REQUIRED',
    'STRUCTURE_RECORD_LIMITS_REFUSED',
    'STRUCTURE_REPORT_LIMIT',
    'STRUCTURE_ROLE_COLUMN_AMBIGUOUS',
    'STRUCTURE_ROLE_COLUMN_REQUIRED',
    'STRUCTURE_ROW_LIMIT',
    'STRUCTURE_ROW_WIDTH_REFUSED',
    'STRUCTURE_SOURCE_CONTEXT_REFUSED',
    'STRUCTURE_SOURCE_DRIFT',
    'STRUCTURE_SOURCE_IDENTITY_REFUSED',
    'STRUCTURE_SOURCE_PIN_MISMATCH',
    'STRUCTURE_SOURCE_RECEIPT_REFUSED',
    'STRUCTURE_TABLE_LIMIT',
    'STRUCTURE_ZIP_DIRECTORY_REFUSED',
    'STRUCTURE_ZIP_MEMBER_AMBIGUOUS',
    'STRUCTURE_ZIP_MEMBER_REFUSED',
})
SEALED_OUTPUT_COMPONENTS = frozenset({"train", "validation", "validation_select", "validation_gate", "test", "rsna", "mimic", "sealed"})


class ReleaseStructureError(PermissionError):
    """Only fixed reason codes cross the reporting boundary."""


def _require(ok, code):
    if not ok:
        raise ReleaseStructureError(code)


def _json(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False, separators=(",", ":"))+"\n").encode()


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _pin(value):
    return type(value) is str and re.fullmatch("[a-f0-9]{64}", value) is not None


def _load_metadata(path, expected):
    _require(_pin(expected), "STRUCTURE_METADATA_PIN_REQUIRED")
    info = Path(path).lstat()
    _require(stat.S_ISREG(info.st_mode) and info.st_size <= 65_536, "STRUCTURE_METADATA_KIND_OR_SIZE_REFUSED")
    raw = Path(path).read_bytes()
    _require(len(raw) <= 65_536 and _sha(raw) == expected, "STRUCTURE_METADATA_PIN_MISMATCH")

    def pairs(items):
        result = {}
        for key, value in items:
            _require(key not in result, "STRUCTURE_METADATA_DUPLICATE_KEY")
            result[key] = value
        return result

    def invalid(_):
        raise ReleaseStructureError("STRUCTURE_METADATA_NONFINITE")

    value = json.loads(raw, object_pairs_hook=pairs, parse_constant=invalid)
    _require(type(value) is dict, "STRUCTURE_METADATA_OBJECT_REQUIRED")
    return value


def _signature(info):
    return (info.st_dev, info.st_ino, info.st_mode, info.st_nlink, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _readonly_container_source(path):
    _require(sys.platform == "linux" and Path("/.dockerenv").is_file(), "STRUCTURE_PINNED_CONTAINER_REQUIRED")
    _require(bool(os.statvfs(path).f_flag & os.ST_RDONLY), "STRUCTURE_READONLY_SOURCE_REQUIRED")
    # The invoking owner binds the actual pinned image ID. This check alone is
    # not platform/image authentication or an approval of real input reads.


def _destination(out, data_root):
    target, source = Path(out), Path(data_root)
    _require(target.is_absolute() and source.is_absolute(), "STRUCTURE_ABSOLUTE_PATHS_REQUIRED")
    _require(not any(part.casefold() in SEALED_OUTPUT_COMPONENTS for part in target.parts), "STRUCTURE_PARTITIONED_OUTPUT_REFUSED")
    _require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", target.name) is not None, "STRUCTURE_OUTPUT_NAME_REFUSED")
    resolved, source_resolved = target.resolve(), source.resolve()
    _require(not resolved.is_relative_to(source_resolved) and not source_resolved.is_relative_to(resolved), "STRUCTURE_INPUT_OUTPUT_OVERLAP")
    _require(not target.exists() and not target.is_symlink(), "STRUCTURE_OUTPUT_EXISTS")
    for parent in reversed(target.parents):
        info = parent.lstat()
        _require(stat.S_ISDIR(info.st_mode) and not stat.S_ISLNK(info.st_mode), "STRUCTURE_OUTPUT_PARENT_REFUSED")
    return target


def _receipt(value):
    keys = {"schema", "relative_path", "bytes", "sha256", "inventory_sha256", "zip_member"}
    _require(set(value) == keys and value["schema"] == "cxr_audit.release_structure_source/1", "STRUCTURE_SOURCE_RECEIPT_REFUSED")
    _require(value["relative_path"] == "master_table.csv.zip" and _pin(value["sha256"]) and _pin(value["inventory_sha256"]), "STRUCTURE_SOURCE_RECEIPT_REFUSED")
    _require(type(value["bytes"]) is int and 22 <= value["bytes"] <= MAX_ARCHIVE, "STRUCTURE_ARCHIVE_LIMIT")
    member = value["zip_member"]
    _require(member is None or (type(member) is str and member), "STRUCTURE_MEMBER_BINDING_REFUSED")
    return value


def _member(archive, expected):
    infos = archive.infolist()
    _require(0 < len(infos) <= 16, "STRUCTURE_ZIP_DIRECTORY_REFUSED")
    names = [item.filename for item in infos]
    _require(len(set(names)) == len(names), "STRUCTURE_ZIP_DIRECTORY_REFUSED")
    for item in infos:
        name = PurePosixPath(item.filename)
        _require(not name.is_absolute() and ".." not in name.parts and "\\" not in item.filename
                 and all(ord(char) >= 32 for char in item.filename), "STRUCTURE_ZIP_DIRECTORY_REFUSED")
    files = [item for item in infos if not item.is_dir()]
    _require(len(files) == 1, "STRUCTURE_ZIP_MEMBER_AMBIGUOUS")
    selected = files[0]
    _require(selected.filename.endswith(".csv") and (expected is None or selected.filename == expected), "STRUCTURE_MEMBER_BINDING_REFUSED")
    _require(not selected.flag_bits & 1 and selected.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
             and 0 < selected.file_size <= MAX_MEMBER
             and stat.S_IFMT(selected.external_attr >> 16) in (0, stat.S_IFREG), "STRUCTURE_ZIP_MEMBER_REFUSED")
    return selected


def _header(archive, member):
    with archive.open(member) as stream:
        raw = stream.readline(MAX_HEADER+1)
    _require(0 < len(raw) <= MAX_HEADER, "STRUCTURE_HEADER_LIMIT")
    terminator = "CRLF" if raw.endswith(b"\r\n") else "LF" if raw.endswith(b"\n") else "EOF"
    payload = raw[:-2] if terminator == "CRLF" else raw[:-1] if terminator == "LF" else raw
    _require(b"\r" not in payload and b"\n" not in payload, "STRUCTURE_HEADER_FRAMING_REFUSED")
    text = payload.decode("utf-8-sig", errors="strict")
    columns = next(csv.reader([text], dialect="excel", strict=True))
    _require(0 < len(columns) <= 256 and len(set(columns)) == len(columns)
             and all(name and name == name.strip() and len(name) <= 256 and all(ord(c) >= 32 for c in name) for name in columns), "STRUCTURE_HEADER_AMBIGUOUS")
    _require(len(columns) > 1 or not any(char in text for char in ";\t"), "STRUCTURE_CSV_DIALECT_AMBIGUOUS")
    return {"sha256": _sha(raw), "columns": columns, "encoding": "utf-8", "bom": raw.startswith(b"\xef\xbb\xbf"),
            "terminator": terminator, "dialect": "excel_comma_doublequote", "bytes": len(raw)}


class _RecordLines:
    """Bound CSV wire characters/UTF-8 bytes across quoted physical lines."""

    def __init__(self, text, limits):
        self.text, self.limits = text, limits
        self.header = True
        self.characters = self.bytes = 0

    def __iter__(self):
        return self

    def __next__(self):
        character_limit = MAX_HEADER if self.header else self.limits["record_characters"]
        byte_limit = MAX_HEADER if self.header else self.limits["record_utf8_bytes"]
        line = self.text.readline(character_limit - self.characters + 1)
        if not line:
            raise StopIteration
        self.characters += len(line)
        self.bytes += len(line.encode("utf-8", errors="strict"))
        _require(self.characters <= character_limit and self.bytes <= byte_limit, "STRUCTURE_LOGICAL_RECORD_LIMIT")
        return line

    def next_record(self):
        self.header = False
        self.characters = self.bytes = 0


@contextmanager
def table_rows(archive, member, header, *, record_limits=None):
    """The one strict whole-table CSV decoder for legacy and private capture.

    Optional identity limits add wire-record and UTF-8 limits. The legacy path
    keeps its original field-character, decoded-row-byte and record-count bounds.
    """
    if record_limits is not None:
        keys = {"field_characters", "field_utf8_bytes", "record_characters", "record_utf8_bytes", "records"}
        _require(type(record_limits) is dict and set(record_limits) == keys
                 and all(type(value) is int and value > 0 for value in record_limits.values())
                 and record_limits["field_characters"] <= MAX_FIELD
                 and record_limits["records"] <= MAX_ROWS, "STRUCTURE_RECORD_LIMITS_REFUSED")
    field_limit = MAX_FIELD if record_limits is None else record_limits["field_characters"]
    previous_limit = csv.field_size_limit(field_limit)
    try:
        with archive.open(member) as source, io.TextIOWrapper(source, encoding="utf-8-sig", errors="strict", newline="") as text:
            lines = text if record_limits is None else _RecordLines(text, record_limits)
            reader = csv.reader(lines, dialect="excel", strict=True)
            _require(next(reader, None) == header["columns"], "STRUCTURE_HEADER_CHANGED")
            if record_limits is not None:
                lines.next_record()

            def rows():
                for ordinal, values in enumerate(reader):
                    _require(len(values) == len(header["columns"]), "STRUCTURE_ROW_WIDTH_REFUSED")
                    sizes = [len(value.encode("utf-8", errors="strict")) for value in values]
                    _require(sum(sizes) <= 2_097_152, "STRUCTURE_ROW_LIMIT")
                    _require(ordinal < (MAX_ROWS if record_limits is None else record_limits["records"]), "STRUCTURE_TABLE_LIMIT")
                    if record_limits is not None:
                        _require(all(size <= record_limits["field_utf8_bytes"] for size in sizes), "STRUCTURE_FIELD_UTF8_LIMIT")
                        lines.next_record()
                    yield values

            yield rows()
    finally:
        csv.field_size_limit(previous_limit)


class _CapturedSource:
    """Live held source; values/digests are private unless separately allowlisted."""

    def __init__(self, path, stream, receipt, identity, raw, code_check):
        self.path, self.stream, self.receipt = path, stream, receipt
        self.identity, self.raw, self.code_check = identity, raw, code_check
        self.before = {"bytes": len(raw), "sha256": _sha(raw)}
        self.after = None
        self.active = True

    def __repr__(self):
        return "<CapturedReleaseSource private>"

    def recheck(self):
        try:
            try:
                _require(self.active and not self.stream.closed, "STRUCTURE_SOURCE_DRIFT")
                self.stream.seek(0)
                digest, size = hashlib.sha256(), 0
                for block in iter(lambda: self.stream.read(1_048_576), b""):
                    size += len(block)
                    _require(size <= MAX_ARCHIVE, "STRUCTURE_SOURCE_DRIFT")
                    digest.update(block)
                self.after = {"bytes": size, "sha256": digest.hexdigest()}
                _require(self.after == self.before
                         and _signature(os.fstat(self.stream.fileno())) == self.identity
                         and _signature(self.path.lstat()) == self.identity, "STRUCTURE_SOURCE_DRIFT")
            finally:
                # Source drift/read failure must not skip the independent code
                # observation, including on a parser-failure unwind.
                if self.code_check is not None:
                    self.code_check()
            return self.after.copy()
        except Exception:  # noqa: BLE001 - no native/private finally-path text
            raise ReleaseStructureError("STRUCTURE_SOURCE_DRIFT") from None


@contextmanager
def capture_source(path, receipt, *, readonly=True, code_check=None):
    """Capture bounded bytes and keep/recheck the same FD/path on every exit.

    Only the internal generated-fixture caller disables the read-only-mount test.
    This is stable drift detection, not immunity to transient host writers.
    """
    _require(type(readonly) is bool, "STRUCTURE_SOURCE_CONTEXT_REFUSED")
    if code_check is not None:
        code_check()
    if readonly:
        _readonly_container_source(path)
    before = path.lstat()
    _require(stat.S_ISREG(before.st_mode) and before.st_nlink == 1
             and before.st_size == receipt["bytes"], "STRUCTURE_SOURCE_IDENTITY_REFUSED")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(path, flags), "rb") as source:
        identity = _signature(os.fstat(source.fileno()))
        _require(identity == _signature(before), "STRUCTURE_SOURCE_DRIFT")
        raw = source.read(receipt["bytes"] + 1)
        captured = _CapturedSource(path, source, receipt, identity, raw, code_check)
        try:
            _require(captured.before == {"bytes": receipt["bytes"], "sha256": receipt["sha256"]}, "STRUCTURE_SOURCE_PIN_MISMATCH")
            yield captured
        finally:
            try:
                captured.recheck()
            finally:
                captured.active = False


def lexical_shape(value):
    """Fixed lexical vocabulary only; never decode labels or sentence meaning."""
    if value == "":
        return "EMPTY_TEXT"
    if value.isspace():
        return "WHITESPACE_ONLY"
    if re.fullmatch(r"\[\s*\]", value):
        return "EMPTY_BRACKETS_TEXT"
    if value.startswith("[") and value.endswith("]"):
        return "BRACKETED_OTHER_TEXT_NOT_DECODED"
    return "OTHER_TEXT_NOT_DECODED"


def literal_label_shape(value):
    """Exact full-field spellings only; never actual nulls or negative labels."""
    return LITERAL_SPELLINGS[value] if value in LITERAL_SPELLINGS else lexical_shape(value)


def sentence_presence(value):
    if value == "":
        return "EMPTY_TEXT"
    return "WHITESPACE_ONLY" if value.isspace() else "NONEMPTY_TEXT"


def normal_group_shape(value):
    """Only the three M18-Q01 A full-field text predicates; never a decoder."""
    _require(type(value) is str, "STRUCTURE_NORMAL_TEXT_REQUIRED")
    if value == "Normal":
        return NORMAL_GROUP_SHAPES[0]
    if re.fullmatch(r'\[[ \t\r\n]*"Normal"[ \t\r\n]*\]', value) is not None:
        return NORMAL_GROUP_SHAPES[1]
    if re.fullmatch(r"\[[ \t\r\n]*'Normal'[ \t\r\n]*\]", value) is not None:
        return NORMAL_GROUP_SHAPES[2]
    return NORMAL_GROUP_SHAPES[3]


def _normal_counts(rows, positions):
    """Pure aggregation beneath the actual-profile guard, also used by controls."""
    counts, total = Counter(), 0
    for values in rows:
        total += 1
        _require(total <= MAX_ROWS, "STRUCTURE_TABLE_LIMIT")
        shape = (literal_label_shape(values[positions["labels"]]),
                 sentence_presence(values[positions["sentences"]]),
                 normal_group_shape(values[positions["groups"]]), "ROLE_NOT_BOUND")
        counts[shape] += 1
    _require(len(counts) <= NORMAL_CELL_LIMIT, "STRUCTURE_PATTERN_LIMIT")
    return counts, total


def _binding(value, receipt, header):
    _require(type(value) is dict and set(value) == {"schema", "source_sha256", "header_sha256", "roles"}
             and value["schema"] == "cxr_audit.release_structure_binding/1"
             and value["source_sha256"] == receipt["sha256"] and value["header_sha256"] == header["sha256"], "STRUCTURE_BINDING_REFUSED")
    roles = value["roles"]
    _require(type(roles) is dict and set(roles) == set(ROLES), "STRUCTURE_BINDING_REFUSED")
    _require(all(type(roles[name]) is str and roles[name] in header["columns"] for name in ("labels", "sentences")), "STRUCTURE_ROLE_COLUMN_REQUIRED")
    selected = [name for name in roles.values() if name is not None]
    _require(all(type(name) is str and name in header["columns"] for name in selected)
             and len(selected) == len(set(selected)), "STRUCTURE_ROLE_COLUMN_AMBIGUOUS")
    return roles


def _normal_metadata_profile(receipt, binding):
    _require(receipt == NORMAL_RECEIPT, "STRUCTURE_NORMAL_SOURCE_PROFILE_REFUSED")
    _require(type(binding) is dict and binding.get("roles") == LITERAL_ROLES, "STRUCTURE_NORMAL_ROLE_PROFILE_REFUSED")
    _binding(binding, receipt, NORMAL_HEADER)


def _normal_archive_profile(member, header):
    _require(_sha(member.filename.encode("utf-8")) == NORMAL_MEMBER_NAME_PIN
             and member.file_size == NORMAL_MEMBER_BYTES, "STRUCTURE_NORMAL_MEMBER_PROFILE_REFUSED")
    _require(header == NORMAL_HEADER, "STRUCTURE_NORMAL_HEADER_PROFILE_REFUSED")


def _archive_report(raw, mode, receipt, binding):
    if mode == "normal-token-census":
        _normal_metadata_profile(receipt, binding)
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        member = _member(archive, receipt["zip_member"])
        header = _header(archive, member)
        if mode == "normal-token-census":
            _normal_archive_profile(member, header)
        result = {"header": header, "member_name_sha256": _sha(member.filename.encode()), "member_declared_bytes": member.file_size,
                  "member_crc_checked": False}
        if mode == "header":
            return result
        roles = _binding(binding, receipt, header)
        positions = {role: header["columns"].index(name) if name is not None else None for role, name in roles.items()}
        counts, total = Counter(), 0
        with table_rows(archive, member, header) as rows:
            if mode == "normal-token-census":
                counts, total = _normal_counts(rows, positions)
            else:
                for values in rows:
                    total += 1
                    if mode == "literal-census":
                        shape = (literal_label_shape(values[positions["labels"]]),
                                 sentence_presence(values[positions["sentences"]]),
                                 lexical_shape(values[positions["groups"]]), "ROLE_NOT_BOUND")
                    else:
                        shape = tuple(lexical_shape(values[positions[role]]) if positions[role] is not None else "ROLE_NOT_BOUND" for role in ROLES)
                    counts[shape] += 1
        patterns = [{**{role+"_shape": value for role, value in zip(ROLES, shape, strict=True)}, "count": count}
                    for shape, count in sorted(counts.items())]
        _require(sum(item["count"] for item in patterns) == total, "STRUCTURE_COUNT_CONSERVATION_REFUSED")
        if mode == "literal-census":
            _require(len(patterns) <= LITERAL_CELL_LIMIT, "STRUCTURE_PATTERN_LIMIT")
            result.update(diagnostic_profile="literal_spellings_v1", pattern_cell_limit=LITERAL_CELL_LIMIT,
                          dimension_outcomes={"labels": list(LITERAL_LABEL_SHAPES), "groups": list(LEXICAL_SHAPES),
                                              "sentences": list(SENTENCE_PRESENCE), "boxes": ["ROLE_NOT_BOUND"]})
        if mode == "normal-token-census":
            _require(total == NORMAL_RECORDS, "STRUCTURE_NORMAL_RECORD_COUNT_REFUSED")
            _require(len(patterns) <= NORMAL_CELL_LIMIT, "STRUCTURE_PATTERN_LIMIT")
            result.update(diagnostic_profile="m18_q01_a_normal_text_v1", pattern_cell_limit=NORMAL_CELL_LIMIT,
                          dimension_outcomes={"labels": list(LITERAL_LABEL_SHAPES), "groups": list(NORMAL_GROUP_SHAPES),
                                              "sentences": list(SENTENCE_PRESENCE), "boxes": ["ROLE_NOT_BOUND"]},
                          m18_pi_final_sha256=NORMAL_PI_FINAL, m18_question_packet_sha256=NORMAL_QUESTION_PACKET,
                          normal_pattern_text_sha256=NORMAL_PATTERN_TEXT_SHA256)
        result.update(total_rows=total, patterns=patterns, roles=roles, member_crc_checked=True,
                      census_scope="WHOLE_TABLE_NO_FILTER_NO_SPLIT_BREAKDOWN")
        return result


def _read_source(path, receipt, mode, binding):
    with capture_source(path, receipt) as captured:
        result = _archive_report(captured.raw, mode, receipt, binding)
    result["source"] = {"bytes": receipt["bytes"], "sha256_before": receipt["sha256"], "sha256_after": receipt["sha256"],
                        "inventory_sha256": receipt["inventory_sha256"]}
    return result


def _read_normal_source(path, receipt, binding, code_execution):
    with capture_source(path, receipt, code_check=code_execution.require_unchanged) as captured:
        result = _archive_report(captured.raw, "normal-token-census", receipt, binding)
    result["source"] = {"bytes": captured.before["bytes"], "sha256_before": captured.before["sha256"],
                        "sha256_after": captured.after["sha256"], "inventory_sha256": receipt["inventory_sha256"]}
    return result


def inspect_release_structure(*, mode, source_receipt, source_receipt_sha256, data_root, out,
                              code_execution, structure_binding=None, structure_binding_sha256=None):
    """Publish ONLY source/header metadata and whole-table aggregate shapes."""
    owned, target, target_identity = False, None, None
    try:
        _require(mode in ("header", "census", "literal-census", "normal-token-census"), "STRUCTURE_MODE_REFUSED")
        census_mode = mode in ("census", "literal-census", "normal-token-census")
        _require(census_mode or (structure_binding is None and structure_binding_sha256 is None), "STRUCTURE_OPTIONS_REFUSED")
        _require(not census_mode or (structure_binding is not None and structure_binding_sha256 is not None), "STRUCTURE_BINDING_REQUIRED")
        target = _destination(out, data_root)  # Partitioned outputs refuse BEFORE source/receipt I/O.
        if mode == "normal-token-census":
            _require(source_receipt_sha256 == NORMAL_RECEIPT_PIN and structure_binding_sha256 == NORMAL_BINDING_PIN,
                     "STRUCTURE_NORMAL_METADATA_PIN_REFUSED")
        receipt = _receipt(_load_metadata(source_receipt, source_receipt_sha256))
        binding = _load_metadata(structure_binding, structure_binding_sha256) if census_mode else None
        if mode == "literal-census":
            _require(binding.get("roles") == LITERAL_ROLES, "STRUCTURE_LITERAL_ROLE_PROFILE_REFUSED")
        if mode == "normal-token-census":
            _normal_metadata_profile(receipt, binding)
        code_execution.require_unchanged()
        target.mkdir()
        owned = True
        target_identity = _signature(target.lstat())[:4]
        if mode == "normal-token-census":
            result = _read_normal_source(Path(data_root)/receipt["relative_path"], receipt, binding, code_execution)
        else:
            result = _read_source(Path(data_root)/receipt["relative_path"], receipt, mode, binding)
        code_execution.require_unchanged()
        schema = "cxr_audit.release_literal_diagnostics/1" if mode == "literal-census" else "cxr_audit.release_structure_inspection/1"
        if mode == "normal-token-census":
            schema = "cxr_audit.release_normal_token_diagnostics/1"
        result.update(schema=schema, stage="S01", status="OBSERVED_NOT_ADMITTED", mode=mode,
                      accepted=False, source_receipt_sha256=source_receipt_sha256, structure_binding_sha256=structure_binding_sha256,
                      code_execution=code_execution.record(), pi_final_sha256=PI_FINAL, da9_final_sha256=DA9_FINAL,
                      negative_policy="UNCHANGED_NORMAL_STUDY_AND_EXACT_WHITELIST_ONLY",
                      lexical_shapes="NOT_A_LABEL_DECODER_OR_NEGATIVE_SENTENCE_CLASSIFIER",
                      sealed_partition_outputs="REFUSED", cohort_membership="NOT_ASSIGNED", real_input_acceptance="HELD",
                      limits={"archive_bytes":MAX_ARCHIVE,"member_bytes":MAX_MEMBER,"header_bytes":MAX_HEADER,"field_characters":MAX_FIELD,"rows":MAX_ROWS},
                      limitations=["header names do not establish semantic roles, types, negative rows, membership or QC",
                                   "empty/missing labels/boxes or sentence presence never establishes category absence",
                                   "no identifiers, row values/hashes/examples or per-split counts are exported",
                                   "read-only mount and before/after checks do not attest the platform or detect every transient host write"])
        if mode == "literal-census":
            result["limitations"].append("literal spelling and sentence presence establish no nullness, absence or finding polarity")
        if mode == "normal-token-census":
            result.update(negative_policy="UNCHANGED_D8_TIERED_NEGATIVES_V3_PRIMARY_AND_WHITELIST_ONLY_SENSITIVITY",
                          da9_scope_clarification_sha256=NORMAL_D8_CLARIFICATION,
                          primary_e2l_coverage="PRIMARY_E2L_COVERAGE_UNRESOLVED")
            result["limitations"].append("Normal-text syntax establishes no clinical Normal/negative membership, purity, category absence or physical decoder")
        raw = _json(result)
        _require(len(raw) <= 1_048_576, "STRUCTURE_REPORT_LIMIT")
        _require(_signature(target.lstat())[:4] == target_identity, "STRUCTURE_OUTPUT_DRIFT")
        with (target/"report.json.pending").open("xb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        code_execution.require_unchanged()
        os.link(target/"report.json.pending", target/"report.json", follow_symlinks=False)
        fsync_dir(target)
        return result
    except Exception as error:  # noqa: BLE001 - never reveal private parser/filesystem exception text
        reason = str(error) if isinstance(error, ReleaseStructureError) and re.fullmatch(r"STRUCTURE_[A-Z0-9_]+", str(error)) else "STRUCTURE_PRIVATE_INPUT_REFUSED"
        if mode == "normal-token-census" and reason not in NORMAL_REFUSAL_CODES:
            reason = "STRUCTURE_PRIVATE_INPUT_REFUSED"
        if owned and target is not None and target_identity is not None:
            try:
                _require(_signature(target.lstat())[:4] == target_identity, "STRUCTURE_OUTPUT_DRIFT")
                with (target/"failure.json").open("xb") as stream:
                    stream.write(_json({"status":"INCOMPLETE_REFUSED", "reason":reason}))
                    stream.flush()
                    os.fsync(stream.fileno())
            except (OSError, ReleaseStructureError):
                pass
        raise ReleaseStructureError(reason) from None
