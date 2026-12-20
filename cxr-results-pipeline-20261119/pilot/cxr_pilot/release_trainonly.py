"""Train-only extract of the PadChest-GR release for the preliminary run (Codex review G2 H1, option A).

``cxr_pilot.cohort.load_release`` reads the whole master table, the whole grounded-report JSON and the whole
projection table and only then drops the non-train rows. This module reads the three files so that no sealed
(non-train) payload is ever parsed into Python objects:

* master table: pass 1 reads only the ``StudyID`` and ``split`` columns and applies load_release's one-split-per-
  study check; pass 2 reads full rows for train studies only (``skiprows`` callable over the non-train rows) and
  is checked against pass 1;
* projection table: pass 1 reads only ``ImageID``; pass 2 reads full rows for the ImageIDs of the train records only;
* grounded-report JSON (a top-level array of objects): a byte-level streaming scanner (string-, escape- and
  depth-aware) splits the array into top-level records and captures only each record's top-level ``"StudyID"``
  string. ``json.loads`` is called on train records only; the bytes of every other record are discarded undecoded.

* CheXmask CSV (PI FINAL 20261118-1137 item 1b): pass 1 reads only ``ImageID``; pass 2 reads the rows of train
  ImageIDs only (``skiprows`` callable) and only the columns ``cxr_pilot.chexmask.extract_subset`` uses.

Every failure raises ``ExtractError`` with a fixed code and a message that holds no path and no identifier.
Nothing here imports torch.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

# Column and key names used by cxr_pilot.cohort.load_release (pilot 01; read there, not changed here).
MASTER_KEY_COLUMNS = ("StudyID", "split")
MASTER_REQUIRED = ("StudyID", "split", "label_group", "PatientID", "PatientAge", "PatientSex_DICOM", "Year")
PROJECTION_KEY = "ImageID"
PROJECTION_REQUIRED = ("ImageID", "MethodProjection", "Projection")
RECORD_REQUIRED = ("StudyID", "ImageID", "findings")
# cxr_pilot.chexmask.COLS (pilot 01; equality is tested), repeated here so this module does not import the geometry code
CHEXMASK_KEY = "ImageID"
CHEXMASK_REQUIRED = ("ImageID", "Dice RCA (Mean)", "Left Lung", "Right Lung", "Heart", "Height", "Width")
TRAIN = "train"

SCHEMA = "prelim01.release_train/1"
MASTER_OUT = "master_table_train.csv"
PROJECTION_OUT = "projection_train.csv"
RELEASE_OUT = "grounded_reports_train.json"
MANIFEST = "MANIFEST.json"
OUT_FILES = (MASTER_OUT, PROJECTION_OUT, RELEASE_OUT)
CONFIG_KEYS = {"master_table": MASTER_OUT, "projection": PROJECTION_OUT, "release_json": RELEASE_OUT}
CHUNK = 1 << 20


class ExtractError(RuntimeError):
    """Fail-closed error with a fixed code; the message never contains a path or an identifier."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(f"{code}{': ' + detail if detail else ''}")
        self.code = code


# ----------------------------------------------------------------------------------------------- master / projection
def _header(path: str | os.PathLike) -> list[str]:
    return list(pd.read_csv(path, dtype=str, keep_default_na=False, nrows=0).columns)


def _read_rows(path: str | os.PathLike, keep_positions: list[int], n_total: int,
               usecols: list[str] | None = None) -> pd.DataFrame:
    """Full rows (or the ``usecols`` columns) at the given 0-based data-row positions only; every other data row is
    skipped by the parser."""
    skip = set(range(1, n_total + 1)) - {i + 1 for i in keep_positions}     # file row 0 is the header
    return pd.read_csv(path, dtype=str, keep_default_na=False, skiprows=lambda r: r in skip, usecols=usecols)


def read_master_trainonly(path: str | os.PathLike) -> tuple[pd.DataFrame, dict[str, int]]:
    """Train rows of the master table (all columns) and the study count per split (from the split column only)."""
    cols = _header(path)
    if any(c not in cols for c in MASTER_REQUIRED) or len(set(cols)) != len(cols):
        raise ExtractError("MASTER_COLUMNS", "required master-table columns missing or duplicated")
    keys = pd.read_csv(path, dtype=str, keep_default_na=False, usecols=list(MASTER_KEY_COLUMNS))
    split_by_study = keys.groupby("StudyID")["split"].agg(lambda s: sorted(set(s)))
    if (split_by_study.map(len) != 1).any():
        raise ExtractError("MASTER_MULTI_SPLIT", "a study carries more than one split value")
    split_by_study = split_by_study.map(lambda s: s[0])
    counts = {str(k): int(v) for k, v in split_by_study.value_counts().sort_index().items()}
    train_studies = set(split_by_study[split_by_study == TRAIN].index)
    pos = [int(i) for i in (keys.index[keys["StudyID"].isin(train_studies)])]
    mt = _read_rows(path, pos, len(keys))
    # pass 2 must return exactly the pass-1 train rows, in order (guards any row-numbering surprise)
    if (len(mt) != len(pos) or list(mt.columns) != cols
            or mt["StudyID"].tolist() != keys["StudyID"].iloc[pos].tolist()
            or (mt["split"] != TRAIN).any()):
        raise ExtractError("MASTER_PASS_MISMATCH", "second master-table pass differs from the first")
    return mt.reset_index(drop=True), counts


def read_projection_trainonly(path: str | os.PathLike, image_ids: set[str]) -> pd.DataFrame:
    """Projection rows of the given (train) ImageIDs only, all columns."""
    cols = _header(path)
    if any(c not in cols for c in PROJECTION_REQUIRED) or len(set(cols)) != len(cols):
        raise ExtractError("PROJECTION_COLUMNS", "required projection columns missing or duplicated")
    ids = pd.read_csv(path, dtype=str, keep_default_na=False, usecols=[PROJECTION_KEY])[PROJECTION_KEY]
    hit = ids.isin(image_ids)
    if ids[hit].duplicated().any():
        raise ExtractError("PROJECTION_DUPLICATE", "a train ImageID occurs more than once in the projection table")
    pos = [int(i) for i in ids.index[hit]]
    proj = _read_rows(path, pos, len(ids))
    if len(proj) != len(pos) or list(proj.columns) != cols or proj[PROJECTION_KEY].tolist() != ids.iloc[pos].tolist():
        raise ExtractError("PROJECTION_PASS_MISMATCH", "second projection pass differs from the first")
    return proj.reset_index(drop=True)


def read_chexmask_trainonly(path: str | os.PathLike, image_ids: set[str]) -> pd.DataFrame:
    """CheXmask rows of the given (train) ImageIDs only, as text, in source order, with the CHEXMASK_REQUIRED columns.
    Pass 1 reads only the ImageID column; pass 2 reads only the rows of train ImageIDs and is checked against pass 1."""
    cols = _header(path)
    if any(c not in cols for c in CHEXMASK_REQUIRED) or len(set(cols)) != len(cols):
        raise ExtractError("CHEXMASK_COLUMNS", "required CheXmask columns missing or duplicated")
    ids = pd.read_csv(path, dtype=str, keep_default_na=False, usecols=[CHEXMASK_KEY])[CHEXMASK_KEY]
    hit = ids.isin(image_ids)
    if ids[hit].duplicated().any():
        raise ExtractError("CHEXMASK_DUPLICATE", "a train ImageID occurs more than once in the CheXmask table")
    pos = [int(i) for i in ids.index[hit]]
    cm = _read_rows(path, pos, len(ids), usecols=list(CHEXMASK_REQUIRED))
    cm = cm[list(CHEXMASK_REQUIRED)]
    if len(cm) != len(pos) or cm[CHEXMASK_KEY].tolist() != ids.iloc[pos].tolist():
        raise ExtractError("CHEXMASK_PASS_MISMATCH", "second CheXmask pass differs from the first")
    return cm.reset_index(drop=True)


def write_csv_atomic(df: pd.DataFrame, path: str | os.PathLike) -> None:
    """Text frame to CSV (LF line ends), written to a temporary file in the same folder and then renamed."""
    _write_atomic(Path(path), lambda fh: fh.write(df.to_csv(index=False, lineterminator="\n").encode("utf-8")))


# ----------------------------------------------------------------------------------------------- JSON array scanner
_STR_SPECIAL = re.compile(rb'["\\\x00-\x1f]')
_NESTED_SPECIAL = re.compile(rb'[{}\[\]"]')
_WS = frozenset(b" \t\n\r")
_HEX = frozenset(b"0123456789abcdefABCDEF")
_ESC_OK = frozenset(b'"\\/bfnrtu')
_SCALAR = frozenset(b"0123456789+-.eEtruefalsn")
_ESC_MAP = {ord('"'): '"', ord("\\"): "\\", ord("/"): "/", ord("b"): "\b", ord("f"): "\f", ord("n"): "\n",
            ord("r"): "\r", ord("t"): "\t"}
_CLOSE = {ord("}"): ord("{"), ord("]"): ord("[")}


def _unescape(raw: bytes) -> str:
    """Decode the body of a JSON string (validated escapes) without json.loads."""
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
    except (UnicodeDecodeError, ValueError, KeyError, IndexError) as exc:
        raise ExtractError("JSON_MALFORMED", "undecodable string") from exc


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


def _fail(detail: str):
    raise ExtractError("JSON_MALFORMED", detail)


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
                    raise ExtractError("JSON_NOT_ARRAY", "top level is not an array")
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
                _fail("content after the top-level array")
            else:
                raise ExtractError("JSON_NOT_RECORDS", "array element is not an object")
            i += 1
            continue
        # ---- inside a top-level record
        if st.in_str:
            if st.u_left:
                if data[i] not in _HEX:
                    _fail("bad unicode escape")
                if st.str_role:
                    st.cap.append(data[i])
                st.u_left -= 1
                i += 1
                continue
            if st.esc:
                c = data[i]
                if c not in _ESC_OK:
                    _fail("bad escape")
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
                _fail("control character in a string")
            if c == ord("\\"):
                if st.str_role:
                    st.cap.append(c)
                st.esc = True
                i = j + 1
                continue
            # closing quote
            st.in_str = False
            if st.str_role == "key":
                st.key = _unescape(bytes(st.cap))
                st.d1 = "colon"
            elif st.str_role == "value":
                if st.key == "StudyID":
                    if st.sid is not None:
                        raise ExtractError("JSON_DUPLICATE_STUDYID", "StudyID key repeated in a record")
                    st.sid = _unescape(bytes(st.cap))
                st.d1 = "comma_or_close"
            st.str_role = ""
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
                    _fail("mismatched bracket")
                st.stack.pop()
                if len(st.stack) == 1:
                    st.d1 = "comma_or_close"
            continue
        # depth == 1: the record's own keys and values
        c = data[i]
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
                raise ExtractError("JSON_STUDYID_NOT_STRING", "StudyID value is not a string")
            if c == ord('"'):
                st.in_str, st.str_role, st.cap = True, "value", bytearray()
            elif c in (ord("{"), ord("[")):
                st.stack.append(c)
            elif c in _SCALAR:
                st.d1 = "scalar"
            else:
                _fail("bad value")
        elif st.d1 == "comma_or_close" and c == ord(","):
            st.d1 = "key"
        elif st.d1 in ("comma_or_close", "key_or_close") and c == ord("}"):
            st.stack.pop()
            st.rec += data[rec_from:i + 1]
            rec_from = None
            st.top = "after_elem"
            st.n_records += 1
            if st.sid is None:
                raise ExtractError("JSON_MISSING_STUDYID", "a record has no top-level StudyID string")
            if st.sid in st.seen:
                raise ExtractError("JSON_DUPLICATE_STUDYID", "a StudyID occurs in two records")
            st.seen.add(st.sid)
            raw, st.rec = bytes(st.rec), bytearray()
            if st.keep(st.sid):
                yield st.sid, raw
            else:
                st.n_discarded += 1          # sealed record: bytes dropped, never decoded
            del raw
        else:
            _fail("unexpected byte in a record")
        i += 1
    if st.top == "in_record" and rec_from is not None:
        st.rec += data[rec_from:]


def scan_records(fh, keep: Callable[[str], bool], chunk: int = CHUNK) -> Iterator[tuple[str, bytes]]:
    """Stream a binary file holding a JSON array of objects; yield (StudyID, raw bytes) of kept records in source
    order. Fails closed (ExtractError) on malformed input, a non-array top level, a non-object element, or a missing,
    non-string or duplicate StudyID. Returns the scanner state as the generator's return value."""
    st = _Scan(keep=keep)
    while True:
        data = fh.read(chunk)
        if not data:
            break
        yield from _feed(st, data)
    if st.top != "end":
        _fail("truncated input")
    return st


def train_records(path: str | os.PathLike, train_ids: set[str], chunk: int = CHUNK) -> tuple[list[bytes], list[dict], int]:
    """Raw bytes and decoded objects of the train records (source order) and the number of discarded records."""
    raws, objs = [], []
    with open(path, "rb") as fh:
        gen = scan_records(fh, lambda s: s in train_ids, chunk)
        while True:
            try:
                sid, raw = next(gen)
            except StopIteration as stop:
                st = stop.value
                break
            try:
                obj = json.loads(raw.decode("utf-8"))          # train records only
            except (UnicodeDecodeError, ValueError) as exc:
                raise ExtractError("JSON_MALFORMED", "a train record does not decode") from exc
            if not isinstance(obj, dict) or obj.get("StudyID") != sid or any(k not in obj for k in RECORD_REQUIRED):
                raise ExtractError("JSON_RECORD_FIELDS", "a train record lacks a required field")
            raws.append(raw)
            objs.append(obj)
    return raws, objs, st.n_discarded


# ----------------------------------------------------------------------------------------------- extract
@dataclass
class Extract:
    master: pd.DataFrame
    projection: pd.DataFrame
    records_raw: list[bytes]
    split_study_counts: dict[str, int]
    counts: dict[str, int]


def extract_release(master_table, release_json, projection, chunk: int = CHUNK) -> Extract:
    mt, split_counts = read_master_trainonly(master_table)
    train_ids = set(mt["StudyID"])
    raws, objs, n_disc = train_records(release_json, train_ids, chunk)
    if len(objs) != len(train_ids):
        raise ExtractError("TRAIN_RECORDS_MISSING", "train studies missing from the grounded-report JSON")
    image_ids = {str(o["ImageID"]) for o in objs}
    proj = read_projection_trainonly(projection, image_ids)
    first = mt.drop_duplicates("StudyID")
    counts = {"train_studies": len(train_ids), "train_patients": int(first["PatientID"].nunique()),
              "train_master_rows": len(mt), "train_records": len(objs), "train_projection_rows": len(proj),
              "discarded_records": int(n_disc)}
    return Extract(mt, proj, raws, split_counts, counts)


def check_against_summary(split_counts: dict[str, int], counts: dict[str, int], summary: dict) -> None:
    """Train study and patient counts and per-split study counts against pilot 01 cohort_summary.json."""
    need = ("n_train_studies", "n_train_patients", "sealed_split_study_counts")
    if any(k not in summary for k in need):
        raise ExtractError("SUMMARY_FIELD_MISSING", "cohort summary lacks a required count")
    sealed = {k: v for k, v in split_counts.items() if k != TRAIN}
    if (split_counts.get(TRAIN) != summary["n_train_studies"] or counts["train_studies"] != summary["n_train_studies"]
            or counts["train_patients"] != summary["n_train_patients"]
            or sealed != {str(k): int(v) for k, v in summary["sealed_split_study_counts"].items()}):
        raise ExtractError("COUNT_MISMATCH", "split or train counts differ from the pilot 01 cohort summary")


def _sha_bytes(path: Path) -> tuple[str, int]:
    h, size = hashlib.sha256(), 0
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(CHUNK), b""):
            h.update(b)
            size += len(b)
    return h.hexdigest(), size


def _write_atomic(path: Path, write: Callable) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        write(fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def write_extract(ex: Extract, out_dir: str | os.PathLike, extra: dict | None = None) -> dict:
    """Write the extract into a staging directory, then rename it to ``out_dir`` (which must not exist)."""
    out = Path(out_dir)
    if out.exists():
        raise ExtractError("OUTPUT_EXISTS", "the output directory already exists")
    stage = out.with_name(out.name + ".partial")
    if stage.exists():
        for f in stage.iterdir():
            f.unlink()
    stage.mkdir(parents=True, exist_ok=True)

    def csv_writer(df):
        return lambda fh: fh.write(df.to_csv(index=False, lineterminator="\n").encode("utf-8"))

    _write_atomic(stage / MASTER_OUT, csv_writer(ex.master))
    _write_atomic(stage / PROJECTION_OUT, csv_writer(ex.projection))
    body = (b"[\n" + b",\n".join(ex.records_raw) + b"\n]\n") if ex.records_raw else b"[]\n"
    _write_atomic(stage / RELEASE_OUT, lambda fh: fh.write(body))
    files = {}
    for name in OUT_FILES:
        sha, size = _sha_bytes(stage / name)
        files[name] = {"sha256": sha, "bytes": size}
    man = {"schema": SCHEMA, "files": files, "counts": ex.counts, "split_study_counts": ex.split_study_counts,
           **(extra or {})}
    _write_atomic(stage / MANIFEST, lambda fh: fh.write((json.dumps(man, indent=2, sort_keys=True) + "\n").encode()))
    os.replace(stage, out)
    return man


def verify_extract(out_dir: str | os.PathLike, summary: dict | None = None) -> dict:
    """Fail-closed check of an extract: manifest schema, exactly the three files with their SHA-256 and sizes, every
    split value of the extracted master table equal to ``train``, and the counts (against ``summary`` if given)."""
    out = Path(out_dir)
    try:
        man = json.loads((out / MANIFEST).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ExtractError("MANIFEST_UNREADABLE", "extract manifest missing or unreadable") from exc
    if not isinstance(man, dict) or man.get("schema") != SCHEMA or set(man.get("files", {})) != set(OUT_FILES):
        raise ExtractError("MANIFEST_SCHEMA", "extract manifest has the wrong schema or file list")
    for name, rec in man["files"].items():
        p = out / name
        if not p.is_file() or _sha_bytes(p) != (rec.get("sha256"), rec.get("bytes")):
            raise ExtractError("MANIFEST_DIGEST", "an extract file differs from its manifest entry")
    split = pd.read_csv(out / MASTER_OUT, dtype=str, keep_default_na=False, usecols=["split"])["split"]
    counts, sc = man.get("counts", {}), man.get("split_study_counts", {})
    if len(split) == 0 or (split != TRAIN).any():
        raise ExtractError("EXTRACT_NOT_TRAIN", "the extracted master table holds a non-train split value")
    if len(split) != counts.get("train_master_rows") or sc.get(TRAIN) != counts.get("train_studies"):
        raise ExtractError("MANIFEST_COUNTS", "extract counts are inconsistent")
    if summary is not None:
        check_against_summary(sc, counts, summary)
    return man


def extract_paths(out_dir: str | os.PathLike) -> dict[str, str]:
    """Config path values (release_json, master_table, projection) that point at an extract directory."""
    out = Path(out_dir)
    return {k: str(out / v) for k, v in CONFIG_KEYS.items()}


def verify_config_paths(paths: dict, summary: dict | None = None) -> dict:
    """The three load_release paths of a config must be the files of ONE verified extract directory."""
    try:
        dirs = {Path(paths[k]).parent for k in CONFIG_KEYS}
        names_ok = all(Path(paths[k]).name == v for k, v in CONFIG_KEYS.items())
    except KeyError as exc:
        raise ExtractError("CONFIG_PATHS", "a load_release path is missing from the config") from exc
    if len(dirs) != 1 or not names_ok:
        raise ExtractError("CONFIG_NOT_EXTRACT", "load_release paths do not point at one train-only extract")
    return verify_extract(dirs.pop(), summary)
