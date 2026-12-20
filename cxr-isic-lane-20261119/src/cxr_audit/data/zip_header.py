"""Generated-only ZIP/header boundary component. Production activation is held.

No ZipExtFile, text wrapper, member extractor, decoder flush or full-member CRC
scan is used. ZIP framing is deliberately limited to single-disk, non-ZIP64
archives without comments/data descriptors. Unknown framing refuses privately.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import stat
import struct
import sys
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from cxr_audit.provenance.status import fsync_dir

POLICY_FINAL = "90086ebbcb1f0624bcf4ed18624d5b55e2cd74af359cc246ec1e458eb01e0cbd"
FIXTURE_COLUMNS = ("FixtureColumn", "FixtureKind")
FIXTURE_CASES = ("stored_lf", "deflated_lf", "deflated_bom_lf", "deflated_bom_crlf")


class HeaderError(PermissionError):
    """Only fixed reason codes cross the output boundary."""


def _require(ok, reason):
    if not ok:
        raise HeaderError(reason)


@dataclass(frozen=True)
class Limits:
    header_bytes: int = 65_536
    compressed_prefix_bytes: int = 262_144
    metadata_bytes: int = 262_144
    central_directory_bytes: int = 65_536
    archive_bytes: int = 67_108_864
    entries: int = 16
    name_bytes: int = 1024
    extra_bytes: int = 4096


LIMITS = Limits()
_EOCD = struct.Struct("<4s4H2IH")
_CENTRAL = struct.Struct("<4s6H3I5H2I")
_LOCAL = struct.Struct("<4s5H3I2H")


@dataclass(frozen=True)
class Frame:
    start: int
    compressed_bytes: int
    uncompressed_bytes: int
    method: int


class _Metadata:
    def __init__(self, stream, size, limits):
        self.stream, self.size, self.limits = stream, size, limits
        self.bytes = 0

    def read(self, offset, count):
        _require(0 <= offset <= self.size and 0 <= count <= self.size - offset,
                 "HEADER_ZIP_FRAMING_REFUSED")
        _require(self.bytes + count <= self.limits.metadata_bytes, "HEADER_METADATA_LIMIT")
        self.bytes += count
        self.stream.seek(offset)
        raw = self.stream.read(count)
        _require(len(raw) == count, "HEADER_ZIP_FRAMING_REFUSED")
        return raw


def _extra(raw):
    offset = 0
    while offset < len(raw):
        _require(offset + 4 <= len(raw), "HEADER_ZIP_FRAMING_REFUSED")
        kind, size = struct.unpack_from("<HH", raw, offset)
        _require(kind != 1 and offset + 4 + size <= len(raw), "HEADER_ZIP_FRAMING_REFUSED")
        offset += 4 + size


def _frame(stream, size, limits=LIMITS):
    """Validate every bounded directory/local entry before payload output."""
    m = _Metadata(stream, size, limits)
    # No backward tail search: it would unnecessarily copy opaque payload bytes,
    # including stored-member bytes, while looking for an end record.
    end_offset = size - _EOCD.size
    (signature, disk, start_disk, local_count, count, cd_size, cd_offset, comment) = \
        _EOCD.unpack(m.read(end_offset, _EOCD.size))
    _require(signature == b"PK\x05\x06" and comment == 0, "HEADER_ZIP_END_RECORD_REFUSED")
    _require(disk == start_disk == 0 and local_count == count and 0 < count <= limits.entries,
             "HEADER_ZIP_DIRECTORY_REFUSED")
    _require(cd_size <= limits.central_directory_bytes and cd_offset + cd_size == end_offset,
             "HEADER_METADATA_LIMIT" if cd_size > limits.central_directory_bytes else "HEADER_ZIP_FRAMING_REFUSED")
    directory = m.read(cd_offset, cd_size)
    cursor, entries, names, csv_entries = 0, [], set(), []
    for _ in range(count):
        _require(cursor + _CENTRAL.size <= len(directory), "HEADER_ZIP_FRAMING_REFUSED")
        fields = _CENTRAL.unpack_from(directory, cursor)
        (signature, _, version, flags, method, time, date, crc, compressed, uncompressed,
         name_size, extra_size, comment_size, disk, _, attributes, local_offset) = fields
        _require(signature == b"PK\x01\x02" and version < 45 and disk == 0
                 and flags & ~0x800 == 0 and method in (0, 8), "HEADER_ZIP_FEATURE_REFUSED")
        _require(0 < name_size <= limits.name_bytes and extra_size <= limits.extra_bytes,
                 "HEADER_METADATA_LIMIT")
        stop = cursor + _CENTRAL.size + name_size + extra_size + comment_size
        _require(stop <= len(directory), "HEADER_ZIP_FRAMING_REFUSED")
        name_raw = directory[cursor + _CENTRAL.size:cursor + _CENTRAL.size + name_size]
        extra = directory[cursor + _CENTRAL.size + name_size:stop - comment_size if comment_size else stop]
        _extra(extra)
        name = name_raw.decode("utf-8" if flags & 0x800 else "ascii", errors="strict")
        path = PurePosixPath(name)
        _require("\x00" not in name and "\\" not in name and ":" not in name
                 and not path.is_absolute() and all(p not in ("", ".", "..") for p in name.rstrip("/").split("/"))
                 and name.casefold() not in names, "HEADER_ZIP_PATH_REFUSED")
        names.add(name.casefold())
        kind = stat.S_IFMT(attributes >> 16)
        is_directory = name.endswith("/")
        _require(kind in (0, stat.S_IFDIR if is_directory else stat.S_IFREG), "HEADER_ZIP_PATH_REFUSED")
        _require(compressed != 0xFFFFFFFF and uncompressed != 0xFFFFFFFF
                 and local_offset != 0xFFFFFFFF, "HEADER_ZIP_FEATURE_REFUSED")
        _require(not is_directory or compressed == uncompressed == 0, "HEADER_ZIP_FRAMING_REFUSED")
        _require(method != 0 or compressed == uncompressed, "HEADER_ZIP_FRAMING_REFUSED")
        local = m.read(local_offset, _LOCAL.size)
        (local_signature, local_version, local_flags, local_method, local_time, local_date,
         local_crc, local_compressed, local_uncompressed, local_name, local_extra) = _LOCAL.unpack(local)
        _require((local_signature, local_version, local_flags, local_method, local_time, local_date,
                  local_crc, local_compressed, local_uncompressed, local_name, local_extra)
                 == (b"PK\x03\x04", version, flags, method, time, date, crc, compressed,
                     uncompressed, name_size, extra_size), "HEADER_ZIP_FRAMING_REFUSED")
        local_fields = m.read(local_offset + _LOCAL.size, name_size + extra_size)
        _require(local_fields == name_raw + extra, "HEADER_ZIP_FRAMING_REFUSED")
        start = local_offset + _LOCAL.size + name_size + extra_size
        _require(start + compressed <= cd_offset, "HEADER_ZIP_FRAMING_REFUSED")
        entries.append((local_offset, start + compressed))
        if not is_directory and name.lower().endswith(".csv"):
            csv_entries.append(Frame(start, compressed, uncompressed, method))
        cursor = stop
    _require(cursor == len(directory) and len(csv_entries) == 1, "HEADER_ZIP_DIRECTORY_REFUSED")
    cursor = 0
    for begin, stop in sorted(entries):
        _require(begin == cursor, "HEADER_ZIP_FRAMING_REFUSED")
        cursor = stop
    _require(cursor == cd_offset, "HEADER_ZIP_FRAMING_REFUSED")
    return csv_entries[0], m.bytes


def _output_bytes(stream, frame, counts, limits):
    """Each yield materializes at most one output byte; no output prefetch."""
    stream.seek(frame.start)
    remaining = frame.compressed_bytes
    if frame.method == 0:
        while remaining:
            _require(counts["compressed_bytes_read"] < limits.compressed_prefix_bytes, "HEADER_COMPRESSED_LIMIT")
            raw = stream.read(1)
            _require(len(raw) == 1, "HEADER_TRUNCATED_STREAM")
            remaining -= 1
            counts["compressed_bytes_read"] += 1
            counts["output_requests"] += 1
            counts["uncompressed_bytes"] += 1
            yield raw
        return
    decoder = zlib.decompressobj(-15)
    pending = b""
    while True:
        counts["output_requests"] += 1
        raw = decoder.decompress(pending, 1)
        pending = decoder.unconsumed_tail
        _require(len(raw) <= 1, "HEADER_OUTPUT_BOUNDARY_REFUSED")
        if raw:
            counts["uncompressed_bytes"] += 1
            yield raw
            continue
        if decoder.eof:
            return
        _require(not pending, "HEADER_STREAM_STALLED")
        _require(remaining > 0, "HEADER_TRUNCATED_STREAM")
        _require(counts["compressed_bytes_read"] < limits.compressed_prefix_bytes, "HEADER_COMPRESSED_LIMIT")
        pending = stream.read(1)
        _require(len(pending) == 1, "HEADER_TRUNCATED_STREAM")
        remaining -= 1
        counts["compressed_bytes_read"] += 1


def _prefix(stream, frame, counts, limits):
    raw = bytearray()
    output = _output_bytes(stream, frame, counts, limits)
    try:
        for _ in range(limits.header_bytes):
            _require(len(raw) < frame.uncompressed_bytes, "HEADER_DECLARED_SIZE_EXHAUSTED")
            try:
                value = next(output)
            except StopIteration:
                raise HeaderError("HEADER_TERMINATOR_MISSING") from None
            raw.extend(value)
            # Ruling 1447 settles LF-only success: never request a byte after CR.
            _require(value != b"\r", "HEADER_CR_REQUIRES_SEPARATE_DISPOSITION")
            _require(value != b"\x00", "HEADER_NUL_REFUSED")
            if value == b"\n":
                return bytes(raw)
        raise HeaderError("HEADER_UNCOMPRESSED_LIMIT")
    finally:
        output.close()  # Closing a generator does not flush or advance zlib.


def _columns(raw, expected_columns):
    _require(type(expected_columns) is tuple and 2 <= len(expected_columns) <= 128
             and all(isinstance(name, str) and len(name) <= 1024
                     and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) for name in expected_columns),
             "HEADER_CONFIRMATION_PROFILE_REFUSED")
    _require(len({name.casefold() for name in expected_columns}) == len(expected_columns),
             "HEADER_CONFIRMATION_PROFILE_REFUSED")
    bom = raw.startswith(b"\xef\xbb\xbf")
    text = raw[3:] if bom else raw
    text = text[:-1].decode("utf-8", errors="strict")
    candidates = []
    for delimiter in (",", ";", "\t"):
        try:
            fields = next(csv.reader([text], delimiter=delimiter, quotechar='"', strict=True))
        except csv.Error:
            continue
        if tuple(fields) == expected_columns:
            candidates.append((delimiter, fields))
    _require(len(candidates) == 1, "HEADER_UNCONFIRMED_OR_AMBIGUOUS")
    delimiter, fields = candidates[0]
    return {"columns": fields, "column_count": len(fields), "encoding": "UTF-8", "utf8_bom": bom,
            "delimiter": delimiter, "quote_character": '"', "terminator": "LF",
            "confirmation": "exact_predeclared_generated_profile_not_release_authority",
            "raw_prefix_bytes": len(raw), "raw_prefix_sha256": hashlib.sha256(raw).hexdigest(),
            "hash_domain": "all consumed uncompressed prefix bytes including optional UTF-8 BOM and LF"}


def _safe(path):
    path = Path(path)
    _require(path.is_absolute() and ".." not in path.parts
             and not str(path).startswith(("//", "\\\\"))
             and all(part.casefold() not in {".env", ".aws", ".ssh", "secrets", "credentials"}
                     for part in path.parts), "HEADER_PATH_REFUSED")
    for part in (path, *path.parents):
        try:
            info = part.lstat()
        except FileNotFoundError:
            continue
        _require(not stat.S_ISLNK(info.st_mode) and not getattr(info, "st_file_attributes", 0) & 0x400,
                 "HEADER_PATH_REFUSED")
    _require(path == path.resolve(), "HEADER_PATH_REFUSED")
    return path


def _signature(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_nlink)


def _digest(stream, maximum):
    stream.seek(0)
    digest, remaining = hashlib.sha256(), maximum
    while remaining:
        block = stream.read(min(65_536, remaining))
        if not block:
            break
        digest.update(block)
        remaining -= len(block)
    return digest.hexdigest()


def inspect_generated_archive(path, *, expected_sha256, expected_bytes, expected_columns, limits=LIMITS):
    """Internal component; the CLI supplies only its own newly generated archive.

    This is not an activated arbitrary-source reader. POSIX identity/hash rechecks
    detect lasting changes, not a transient writer restoring bytes between checks.
    """
    try:
        _require(type(limits) is Limits and all(type(value) is int and 0 < value <= vars(LIMITS)[key]
                 for key, value in vars(limits).items()), "HEADER_LIMIT_PROFILE_REFUSED")
        _require(type(expected_bytes) is int and 0 < expected_bytes <= limits.archive_bytes
                 and isinstance(expected_sha256, str) and re.fullmatch("[0-9a-f]{64}", expected_sha256),
                 "HEADER_INPUT_IDENTITY_REFUSED")
        path = _safe(path)
        before = path.lstat()
        _require(stat.S_ISREG(before.st_mode) and before.st_nlink == 1
                 and before.st_size == expected_bytes, "HEADER_INPUT_IDENTITY_REFUSED")
        parents = {p: (p.stat().st_dev, p.stat().st_ino) for p in path.parents}
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        with os.fdopen(os.open(path, flags), "rb", buffering=0) as stream:
            opened = os.fstat(stream.fileno())
            _require(_signature(opened) == _signature(before), "HEADER_INPUT_DRIFT")
            _require(_digest(stream, expected_bytes) == expected_sha256, "HEADER_INPUT_IDENTITY_REFUSED")
            try:
                frame, metadata_bytes = _frame(stream, expected_bytes, limits)
                counts = {"metadata_bytes_read": metadata_bytes, "compressed_bytes_read": 0,
                          "uncompressed_bytes": 0, "output_requests": 0,
                          "max_output_bytes_per_request": 1, "compressed_read_chunk_bytes": 1}
                prefix = _prefix(stream, frame, counts, limits)
                observed = _columns(prefix, expected_columns)
            finally:
                _require(_digest(stream, expected_bytes) == expected_sha256 and _signature(os.fstat(stream.fileno()))
                         == _signature(opened), "HEADER_INPUT_DRIFT")
                _safe(path)
                _require(_signature(path.lstat()) == _signature(opened)
                         and all((p.stat().st_dev, p.stat().st_ino) == identity for p, identity in parents.items()),
                         "HEADER_INPUT_DRIFT")
        return {"header": observed, "reader_counts": counts, "compression_method": frame.method,
                "input": {"bytes": expected_bytes, "sha256": expected_sha256},
                "runtime": {"python": sys.version.split()[0], "zlib": zlib.ZLIB_RUNTIME_VERSION},
                "member_crc_verified": False, "complete_deflate_stream_verified": False,
                "opaque_payload_input_bound_bytes": limits.compressed_prefix_bytes,
                "native_compressed_bit_consumption": "NOT_OBSERVED" if frame.method == 8 else "NOT_APPLICABLE",
                "input_bound_scope": "entire payload prefix supplied; not a measured native bit-lookahead distance",
                "limits": vars(limits).copy()}
    except HeaderError:
        raise
    except (OSError, UnicodeError, ValueError, TypeError, struct.error, zlib.error, csv.Error):
        raise HeaderError("HEADER_INVALID_OR_INCOMPLETE_INPUT") from None


def _directory(path):
    path = _safe(path)
    info = path.lstat()
    _require(stat.S_ISDIR(info.st_mode), "HEADER_PATH_REFUSED")
    return (info.st_dev, info.st_ino)


def _write(path, raw, directory_identity):
    _require(_directory(path.parent) == directory_identity, "HEADER_PUBLICATION_DRIFT")
    _safe(path)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    fsync_dir(path.parent)
    _require(_directory(path.parent) == directory_identity, "HEADER_PUBLICATION_DRIFT")


def _source_unchanged(path, expected_identity, expected_digest):
    _safe(path)
    _require(_signature(path.lstat()) == expected_identity, "HEADER_PUBLICATION_DRIFT")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(path, flags), "rb", buffering=0) as stream:
        _require(_signature(os.fstat(stream.fileno())) == expected_identity
                 and _digest(stream, expected_identity[2]) == expected_digest, "HEADER_PUBLICATION_DRIFT")
    _require(_signature(path.lstat()) == expected_identity, "HEADER_PUBLICATION_DRIFT")


def _published(root, identity, raw):
    _require(_directory(root) == identity, "HEADER_PUBLICATION_DRIFT")
    staged, published = root / "report.json.pending", root / "report.json"
    _safe(staged)
    _safe(published)
    with os.fdopen(os.open(published, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                           | getattr(os, "O_NONBLOCK", 0)), "rb", buffering=0) as stream:
        info = os.fstat(stream.fileno())
        _require(stat.S_ISREG(info.st_mode) and info.st_nlink == 2
                 and _signature(info) == _signature(staged.lstat()) == _signature(published.lstat())
                 and stream.read(len(raw) + 1) == raw, "HEADER_PUBLICATION_DRIFT")
    _require(_directory(root) == identity, "HEADER_PUBLICATION_DRIFT")


def _json(raw):
    return (json.dumps(raw, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def produce_header_inspection(*, mode, case=None, out=None, code_execution=None):
    """Production refuses before paths/code identity/inputs are accessed."""
    _require(mode == "synthetic_fixture", "HEADER_PRODUCTION_ACTIVATION_HELD")
    _require(case in FIXTURE_CASES and out is not None and code_execution is not None,
             "HEADER_GENERATED_ONLY_OPTIONS_REQUIRED")
    root, owned, identity = None, False, None
    try:
        code_execution.require_unchanged()
        root = _safe(Path(out))
        code_root = Path(__file__).resolve().parents[3]
        _require(not root.is_relative_to(code_root), "HEADER_OUTPUT_INSIDE_CODE_REFUSED")
        parent_identity = _directory(root.parent)
        _require(not root.exists(), "HEADER_OUTPUT_EXISTS")
        root.mkdir(mode=0o700)
        owned = True
        fsync_dir(root.parent)
        _require(_directory(root.parent) == parent_identity, "HEADER_PUBLICATION_DRIFT")
        identity = _directory(root)
        _write(root / "pending.json", _json({"status": "INCOMPLETE_GENERATED_HEADER_ATTEMPT",
               "code_execution": code_execution.record()}), identity)
        payload = (b"\xef\xbb\xbf" if "bom" in case else b"") + b"FixtureColumn,FixtureKind"
        payload += b"\r\n" if case.endswith("crlf") else b"\n"
        payload += b"GENERATED_PRIVATE_SENTINEL,generated\n"
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            info = zipfile.ZipInfo("fixture.csv", date_time=(2020, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_STORED if case == "stored_lf" else zipfile.ZIP_DEFLATED
            archive.writestr(info, payload)
        archive_bytes = buffer.getvalue()
        archive_hash = hashlib.sha256(archive_bytes).hexdigest()
        source = root / "generated.zip"
        _write(source, archive_bytes, identity)
        source_identity = _signature(source.lstat())
        result = inspect_generated_archive(source, expected_sha256=archive_hash,
                    expected_bytes=len(archive_bytes), expected_columns=FIXTURE_COLUMNS)
        result.update({"schema": "cxr_audit.generated_zip_header_inspection/1", "stage": "S01",
                       "status": "SYNTHETIC_HEADER_OBSERVED_NOT_ACCEPTED", "mode": mode, "fixture_case": case,
                       "reader_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                       "code_execution": code_execution.record(), "accepted": False,
                       "source_format_authority": "PENDING_SOURCE_CONTRACT",
                       "pi_policy_status": "PI_POLICY_CONFIRMED_D_A9", "pi_final_sha256": POLICY_FINAL,
                       "physical_negative_row_status": "ORIGINAL_NEGATIVE_ROW_ENCODING_PENDING",
                       "production_signer": None, "production_binder_allowlist": [], "real_caller": "HELD",
                       "limitations": ["generated fixture only; no original header observation",
                           "header spelling does not establish types/nulls/row classes/joins/negatives/population/QC",
                           "prefix observation does not verify full-member CRC or stream integrity",
                           "bounded rechecks detect lasting drift, not a transient writer between checks",
                           "production activation and native writer-denying handle remain separately held"]})
        raw = _json(result)
        _write(root / "report.json.pending", raw, identity)
        code_execution.require_unchanged()
        _source_unchanged(source, source_identity, archive_hash)
        _require(_directory(root) == identity, "HEADER_PUBLICATION_DRIFT")
        os.link(root / "report.json.pending", root / "report.json", follow_symlinks=False)
        fsync_dir(root)
        code_execution.require_unchanged()
        _published(root, identity, raw)
        _source_unchanged(source, source_identity, archive_hash)
        return result
    except Exception as error:  # noqa: BLE001 - private exceptions never cross the CLI
        reason = str(error) if isinstance(error, HeaderError) and re.fullmatch("HEADER_[A-Z0-9_]+", str(error)) \
            else "HEADER_PRIVATE_ATTEMPT_REFUSED"
        if owned and identity is not None:
            try:
                _require(_directory(root) == identity, "HEADER_PUBLICATION_DRIFT")
                _write(root / "failure.json", _json({"status": "INCOMPLETE_REFUSED", "reason": reason}), identity)
            except (OSError, HeaderError):
                pass  # Preserve the original root and all bytes; never repair or overwrite.
        raise HeaderError(reason) from None
