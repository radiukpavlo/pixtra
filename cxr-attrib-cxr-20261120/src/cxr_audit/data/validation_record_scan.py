"""Byte-level record splitter and minimal-field finding decoder for the validation allocation (G3 design R5 2.1, 2.6).

Two pure functions over bytes, with no file access, no logging and no ``json`` import:

* ``scan_records(fh, keep)`` splits a binary stream holding a JSON array of objects into top-level records and
  captures only each record's top-level ``"StudyID"`` string. It is a port of the pilot's
  ``release_trainonly.scan_records`` (string-, escape- and depth-aware); src never imports pilot. The bytes of every
  record whose StudyID is not kept are discarded undecoded.
* ``decode_minimal(raw, label_reducer)`` decodes from one kept record ONLY the top-level ``StudyID`` and ``ImageID``
  strings and, inside each element of ``findings``, the ``abnormal`` literal and, only when it is true, the
  ``labels`` strings, which are handed at once to ``label_reducer`` and not kept. ``sentence_en`` is checked to be a
  non-empty JSON string by its byte structure; its characters are never decoded. Every other value is skipped
  undecoded. Value spans are located first and decoded after, whatever the key order.

All string decoding goes through ``_decode_string``, so a test can instrument the one place where a value can be
materialised. Errors carry a fixed kind and never a value, an identifier or a path.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

CHUNK = 1 << 20
MAX_DEPTH = 64


class RecordScanError(RuntimeError):
    """The record stream is malformed. ``kind`` is a fixed word; the message holds no value."""

    def __init__(self, kind: str) -> None:
        super().__init__(kind)
        self.kind = kind


class RecordDecodeError(RuntimeError):
    """A kept record fails the minimal-field contract. ``kind`` is a fixed word; the message holds no value."""

    def __init__(self, kind: str) -> None:
        super().__init__(kind)
        self.kind = kind


class WhitelistComparisonNotAuthorized(PermissionError):
    """Q-G3-7 B (``sentence_en`` byte comparison with a frozen whitelist) needs explicit PI authority; refused."""


# ----------------------------------------------------------------------------------------------- string decoding
_ESC_MAP = {ord('"'): '"', ord("\\"): "\\", ord("/"): "/", ord("b"): "\b", ord("f"): "\f", ord("n"): "\n",
            ord("r"): "\r", ord("t"): "\t"}


def _decode_string(raw: bytes) -> str:
    """Decode the body of a JSON string (escapes already validated). The only value-decoding function here."""
    try:
        if b"\\" not in raw:
            return raw.decode("utf-8")
        out, i = [], 0
        while True:
            j = raw.find(b"\\", i)
            if j < 0:
                out.append(raw[i:].decode("utf-8"))
                return "".join(out)
            out.append(raw[i:j].decode("utf-8"))
            c = raw[j + 1]
            if c == ord("u"):
                code = int(raw[j + 2:j + 6], 16)
                i = j + 6
                if 0xD800 <= code < 0xDC00 and raw[i:i + 2] == b"\\u":
                    low = int(raw[i + 2:i + 6], 16)
                    if 0xDC00 <= low < 0xE000:
                        code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00)
                        i += 6
                out.append(chr(code))
            else:
                out.append(_ESC_MAP[c])
                i = j + 2
    except (UnicodeDecodeError, ValueError, KeyError, IndexError):
        raise RecordScanError("undecodable_string") from None


# ----------------------------------------------------------------------------------------------- record splitter
_STR_SPECIAL = re.compile(rb'["\\\x00-\x1f]')
_NESTED_SPECIAL = re.compile(rb'[{}\[\]"]')
_WS = frozenset(b" \t\n\r")
_HEX = frozenset(b"0123456789abcdefABCDEF")
_ESC_OK = frozenset(b'"\\/bfnrtu')
_SCALAR = frozenset(b"0123456789+-.eEtruefalsn")
_CLOSE = {ord("}"): ord("{"), ord("]"): ord("[")}


@dataclass
class _Scan:
    keep: Callable[[str], bool]
    top: str = "start"               # start | first | after_elem | after_comma | in_record | end
    stack: bytearray = field(default_factory=bytearray)
    d1: str = ""                     # depth-1 state: key_or_close | key | colon | value | scalar | comma_or_close
    in_str: bool = False
    str_role: str = ""               # key | value | "" (nested)
    esc: bool = False
    u_left: int = 0
    cap: bytearray = field(default_factory=bytearray)
    key: str = ""
    sid: str | None = None
    rec: bytearray = field(default_factory=bytearray)
    seen: set = field(default_factory=set)
    n_records: int = 0
    n_discarded: int = 0


def _fail(kind: str = "malformed"):
    raise RecordScanError(kind)


def _feed(st: _Scan, data: bytes) -> Iterator[tuple[str, bytes]]:
    """Advance the scanner over one chunk; yield (StudyID, raw bytes) of each finished record that is kept."""
    i, n = 0, len(data)
    rec_from = 0 if st.top == "in_record" else None
    while i < n:
        if st.top != "in_record":
            b = data[i]
            if b in _WS:
                i += 1
                continue
            if st.top == "start":
                if b != ord("["):
                    _fail("not_array")
                st.top = "first"
            elif st.top in ("first", "after_comma") and b == ord("{"):
                st.top, st.stack, st.d1, st.key, st.sid = "in_record", bytearray(b"{"), "key_or_close", "", None
                st.rec = bytearray()
                rec_from = i
            elif st.top == "first" and b == ord("]"):
                st.top = "end"
            elif st.top == "after_elem" and b == ord(","):
                st.top = "after_comma"
            elif st.top == "after_elem" and b == ord("]"):
                st.top = "end"
            elif st.top == "end":
                _fail("content_after_array")
            else:
                _fail("element_not_object")
            i += 1
            continue
        # ---- inside a top-level record
        if st.in_str:
            if st.u_left:
                if data[i] not in _HEX:
                    _fail()
                if st.str_role:
                    st.cap.append(data[i])
                st.u_left -= 1
                i += 1
                continue
            if st.esc:
                c = data[i]
                if c not in _ESC_OK:
                    _fail()
                if st.str_role:
                    st.cap.append(c)
                st.esc = False
                st.u_left = 4 if c == ord("u") else 0
                i += 1
                continue
            m = _STR_SPECIAL.search(data, i)
            j = m.start() if m else n
            if st.str_role:
                st.cap += data[i:j]
            if not m:
                i = n
                continue
            c = data[j]
            if c < 0x20:
                _fail()
            if c == ord("\\"):
                if st.str_role:
                    st.cap.append(c)
                st.esc = True
                i = j + 1
                continue
            st.in_str = False          # closing quote
            if st.str_role == "key":
                st.key = _decode_string(bytes(st.cap))
                st.d1 = "colon"
            elif st.str_role == "value":
                if st.key == "StudyID":
                    if st.sid is not None:
                        _fail("duplicate_studyid_key")
                    st.sid = _decode_string(bytes(st.cap))
                st.d1 = "comma_or_close"
            st.str_role = ""
            st.cap = bytearray()
            i = j + 1
            continue
        depth = len(st.stack)
        if depth > 1:
            m = _NESTED_SPECIAL.search(data, i)
            if not m:
                i = n
                continue
            j, c = m.start(), data[m.start()]
            i = j + 1
            if c == ord('"'):
                st.in_str, st.str_role = True, ""
            elif c in (ord("{"), ord("[")):
                st.stack.append(c)
            else:
                if st.stack[-1] != _CLOSE[c]:
                    _fail()
                st.stack.pop()
                if len(st.stack) == 1:
                    st.d1 = "comma_or_close"
            continue
        c = data[i]                    # depth == 1: the record's own keys and values
        if st.d1 == "scalar":
            if c in _SCALAR:
                i += 1
                continue
            st.d1 = "comma_or_close"
        if c in _WS:
            i += 1
            continue
        if st.d1 in ("key_or_close", "key") and c == ord('"'):
            st.in_str, st.str_role, st.cap = True, "key", bytearray()
        elif st.d1 == "colon" and c == ord(":"):
            st.d1 = "value"
        elif st.d1 == "value":
            if st.key == "StudyID" and c != ord('"'):
                _fail("studyid_not_string")
            if c == ord('"'):
                st.in_str, st.str_role, st.cap = True, "value", bytearray()
            elif c in (ord("{"), ord("[")):
                st.stack.append(c)
            elif c in _SCALAR:
                st.d1 = "scalar"
            else:
                _fail()
        elif st.d1 == "comma_or_close" and c == ord(","):
            st.d1 = "key"
        elif st.d1 in ("comma_or_close", "key_or_close") and c == ord("}"):
            st.stack.pop()
            st.rec += data[rec_from:i + 1]
            rec_from = None
            st.top = "after_elem"
            st.n_records += 1
            if st.sid is None:
                _fail("missing_studyid")
            if st.sid in st.seen:
                _fail("duplicate_studyid")
            st.seen.add(st.sid)
            raw, st.rec = bytes(st.rec), bytearray()
            if st.keep(st.sid):
                yield st.sid, raw
            else:
                st.n_discarded += 1    # not kept: bytes dropped, never decoded
            del raw
        else:
            _fail()
        i += 1
    if st.top == "in_record" and rec_from is not None:
        st.rec += data[rec_from:]


def scan_records(fh, keep: Callable[[str], bool], chunk: int = CHUNK) -> Iterator[tuple[str, bytes]]:
    """Stream a binary file holding a JSON array of objects; yield (StudyID, raw bytes) of kept records in source
    order. Fails closed (``RecordScanError``) on malformed input, a non-array top level, a non-object element, or a
    missing, non-string or duplicate StudyID (kind ``duplicate_studyid`` for a StudyID in two records)."""
    st = _Scan(keep=keep)
    while True:
        data = fh.read(chunk)
        if not data:
            break
        yield from _feed(st, data)
    if st.top != "end":
        _fail("truncated")
    return st


# ----------------------------------------------------------------------------------------------- span parser
_NUMBER = re.compile(rb"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")


def _derr(kind: str = "malformed"):
    raise RecordDecodeError(kind)


def _ws(buf: bytes, i: int) -> int:
    n = len(buf)
    while i < n and buf[i] in _WS:
        i += 1
    return i


def _string_end(buf: bytes, i: int) -> int:
    """``buf[i]`` is the opening quote; validate escapes and control bytes; return the index after the closing
    quote. Nothing is decoded."""
    n, i = len(buf), i + 1
    while True:
        m = _STR_SPECIAL.search(buf, i)
        if not m:
            _derr()
        j = m.start()
        c = buf[j]
        if c == ord('"'):
            return j + 1
        if c < 0x20:
            _derr()
        if j + 1 >= n or buf[j + 1] not in _ESC_OK:
            _derr()
        if buf[j + 1] == ord("u"):
            if j + 6 > n or any(b not in _HEX for b in buf[j + 2:j + 6]):
                _derr()
            i = j + 6
        else:
            i = j + 2


def _value_end(buf: bytes, i: int, depth: int) -> int:
    if depth > MAX_DEPTH:
        _derr("too_deep")
    if i >= len(buf):
        _derr()
    c = buf[i]
    if c == ord('"'):
        return _string_end(buf, i)
    if c == ord("{"):
        return _members(buf, i, depth + 1)[1]
    if c == ord("["):
        return _elements(buf, i, depth + 1)[1]
    for lit in (b"true", b"false", b"null"):
        if buf.startswith(lit, i):
            return i + len(lit)
    m = _NUMBER.match(buf, i)
    if not m:
        _derr()
    return m.end()


def _members(buf: bytes, i: int, depth: int) -> tuple[list[tuple[bytes, int, int]], int]:
    """Object at ``buf[i] == '{'``: (raw key bodies with value spans, end index). Values are not decoded."""
    out: list[tuple[bytes, int, int]] = []
    i = _ws(buf, i + 1)
    if i < len(buf) and buf[i] == ord("}"):
        return out, i + 1
    while True:
        if i >= len(buf) or buf[i] != ord('"'):
            _derr()
        kend = _string_end(buf, i)
        key = buf[i + 1:kend - 1]
        i = _ws(buf, kend)
        if i >= len(buf) or buf[i] != ord(":"):
            _derr()
        vstart = _ws(buf, i + 1)
        vend = _value_end(buf, vstart, depth)
        out.append((key, vstart, vend))
        i = _ws(buf, vend)
        if i < len(buf) and buf[i] == ord(","):
            i = _ws(buf, i + 1)
            continue
        if i < len(buf) and buf[i] == ord("}"):
            return out, i + 1
        _derr()


def _elements(buf: bytes, i: int, depth: int) -> tuple[list[tuple[int, int]], int]:
    """Array at ``buf[i] == '['``: (element spans, end index). Elements are not decoded."""
    out: list[tuple[int, int]] = []
    i = _ws(buf, i + 1)
    if i < len(buf) and buf[i] == ord("]"):
        return out, i + 1
    while True:
        vend = _value_end(buf, i, depth)
        out.append((i, vend))
        i = _ws(buf, vend)
        if i < len(buf) and buf[i] == ord(","):
            i = _ws(buf, i + 1)
            continue
        if i < len(buf) and buf[i] == ord("]"):
            return out, i + 1
        _derr()


def _keyed(buf: bytes, members: list[tuple[bytes, int, int]]) -> dict[str, tuple[int, int]]:
    """Key -> value span. Keys are structure and are decoded; a repeated key is refused."""
    spans: dict[str, tuple[int, int]] = {}
    for raw_key, start, end in members:
        try:
            key = _decode_string(raw_key)
        except RecordScanError:
            _derr()
        if key in spans:
            _derr("duplicate_key")
        spans[key] = (start, end)
    return spans


def _string_value(buf: bytes, span: tuple[int, int], kind: str) -> str:
    start, end = span
    if buf[start] != ord('"'):
        _derr(kind)
    try:
        return _decode_string(buf[start + 1:end - 1])
    except RecordScanError:
        _derr(kind)


# ----------------------------------------------------------------------------------------------- minimal decoder
@dataclass(frozen=True)
class MinimalFinding:
    abnormal: bool
    present: frozenset          # label_reducer's result for an abnormal finding; empty for a negative


@dataclass(frozen=True)
class MinimalRecord:
    study_id: str
    image_id: str
    findings: tuple[MinimalFinding, ...]


def decode_minimal(raw: bytes, label_reducer: Callable[[tuple[str, ...]], frozenset], *,
                   whitelist: object = None) -> MinimalRecord:
    """Decode the O1a minimal fields of one kept record (design 2.6). Refusals (``RecordDecodeError``):

    * ``findings`` missing or not an array, or an element that is not an object (S01 code 15 mirror);
    * ``abnormal`` not the literal true or false (padchest_gr.py:369-370);
    * ``sentence_en`` missing, not a string, or the empty string (371-372), checked on bytes only;
    * ``labels`` of an abnormal finding missing or not an array of non-empty strings (src ``_tokens``);
    * a repeated key in the record or in a finding (stricter than ``json.loads``, which keeps the last).

    ``label_reducer`` receives the abnormal finding's labels as a tuple and returns its reduction (the casing refusal
    happens there); the label tuple does not outlive the finding. A negative finding's ``labels`` are never read and
    may be absent. ``whitelist`` is the Q-G3-7 B hook: any value other than None is refused, because the
    ``sentence_en`` comparison needs PI authority.
    """
    if whitelist is not None:
        raise WhitelistComparisonNotAuthorized("Q-G3-7 B is not authorized")
    i = _ws(raw, 0)
    if i >= len(raw) or raw[i] != ord("{"):
        _derr("record_not_object")
    members, end = _members(raw, i, 1)
    if _ws(raw, end) != len(raw):
        _derr()
    top = _keyed(raw, members)
    if "StudyID" not in top or "ImageID" not in top:
        _derr("identifier_missing")
    study_id = _string_value(raw, top["StudyID"], "identifier_not_string")
    image_id = _string_value(raw, top["ImageID"], "identifier_not_string")
    if "findings" not in top or raw[top["findings"][0]] != ord("["):
        _derr("findings_missing")
    fstart = top["findings"][0]
    elements, _ = _elements(raw, fstart, 2)
    findings = []
    for estart, _eend in elements:
        if raw[estart] != ord("{"):
            _derr("finding_not_object")
        fspans = _keyed(raw, _members(raw, estart, 3)[0])
        if "abnormal" not in fspans:
            _derr("abnormal_not_boolean")
        a0, a1 = fspans["abnormal"]
        literal = raw[a0:a1]
        if literal not in (b"true", b"false"):
            _derr("abnormal_not_boolean")
        if "sentence_en" not in fspans:
            _derr("sentence_missing")
        s0, s1 = fspans["sentence_en"]
        if raw[s0] != ord('"') or s1 - s0 <= 2:
            _derr("sentence_missing")
        if literal == b"false":
            findings.append(MinimalFinding(False, frozenset()))
            continue
        if "labels" not in fspans or raw[fspans["labels"][0]] != ord("["):
            _derr("labels_invalid")
        lstart = fspans["labels"][0]
        labels = []
        for t0, t1 in _elements(raw, lstart, 4)[0]:
            token = _string_value(raw, (t0, t1), "labels_invalid")
            if not token:
                _derr("labels_invalid")
            labels.append(token)
        reduced = label_reducer(tuple(labels))
        del labels
        findings.append(MinimalFinding(True, frozenset(reduced)))
    return MinimalRecord(study_id, image_id, tuple(findings))
