"""S01a pure format component. No original opener or original capability exists.

Public binding checks establish shapes only. Internal I/O helpers are for generated
fixtures, are unreachable from the CLI, and qualify no native carrier properties.
"""

from __future__ import annotations

import codecs
import hashlib
import json
import os
import stat
import sys

MAX_INPUT_BYTES = 8_388_608
EXPECTED_INPUT_BYTES = 6_287_733
MAX_DEPTH = 32
MAX_NODES = 2_000_000
MAX_STRING_BYTES = 1_048_576
MAX_ADMIN_BYTES = 16_384
MAX_CAPSULE_BYTES = 8_192
SCOPE_SHA256 = '3182394eb653bcc2efbd3c7c7bf7a39fbb3e4ed79bb8755e0d0f74563ba805e9'
PI_SHA256 = '0af5579fdc951102cc4562712cc356fcc498e9c0dec3b4c3cda64ba2dd518a9c'
CANDIDATE_SHA256 = 'efa16513850dc10f87073debb9c4b3ae1d0a1ae611f01b5705e808179854b14b'
INVENTORY_SHA256 = '4fff05ce193c04393d42f75e7fc852e72893410a0f2f8883e0abd16efda542be'
KINDS = ('object', 'array', 'string', 'number', 'boolean', 'null')
REFUSALS = frozenset((
    'AUTHORITY_NOT_BOUND', 'REQUEST_REFUSED', 'PLATFORM_REFUSED', 'PRIVATE_CHANNEL_REFUSED',
    'SOURCE_CUSTODY_REFUSED', 'INPUT_BYTES_REFUSED', 'SOURCE_DIGEST_REFUSED', 'CODE_CUSTODY_REFUSED',
    'UTF8_REFUSED', 'JSON_SYNTAX_REFUSED', 'DUPLICATE_KEY_REFUSED', 'DEPTH_LIMIT_REFUSED',
    'NODE_LIMIT_REFUSED', 'STRING_LIMIT_REFUSED', 'TRAILING_CONTENT_REFUSED', 'RESOURCE_REFUSED',
    'IO_REFUSED', 'INTERNAL_REFUSED', 'CAPSULE_DELIVERY_REFUSED',
))
_CAPSULE_FIELDS = (
    'schema', 'state', 'approved_source_and_inventory_refs', 'reviewed_code_ref',
    'source_digest_matches', 'source_unchanged', 'code_unchanged', 'complete_consumption',
    'top_level_kind', 'max_container_depth', 'syntax_node_totals', 'object_key_occurrence_total',
    'refusal', 'scientific_admission', 'annotation_role_accepted', 'caller_activation',
)
_CHECK_FIELDS = ('source_digest_matches', 'source_unchanged', 'code_unchanged', 'delivery_ready', 'refusal')
_STATS_FIELDS = ('top_level_kind', 'max_container_depth', 'syntax_node_totals', 'object_key_occurrence_total')
_CARRIER_PREDICATES = (
    'in_container_private_capture', 'logging_disabled', 'worker_core_zero', 'carrier_core_zero',
    'isolated_bootstrap', 'no_writable_cwd', 'image_matches', 'all_loaded_origins_match',
    'preaccess_code_check', 'post_code_check', 'original_objects_excluded',
)


class FormatRefusal(PermissionError):
    """Explicit payload/code/args are fixed; tracebacks/context stay carrier-private."""

    def __init__(self, code):
        self.code = code if type(code) is str and code in REFUSALS else 'INTERNAL_REFUSED'
        super().__init__(self.code)


def _require(condition, code):
    if not condition:
        raise FormatRefusal(code)


def _record(value, fields):
    return (type(value) is dict and all(type(key) is str for key in value)
            and set(value) == set(fields))


def _pin(value, width=64):
    return type(value) is str and len(value) == width and all(c in '0123456789abcdef' for c in value)


def _code_ref(value):
    return (_record(value, ('source_manifest_sha256', 'merged_commit', 'review_sha256'))
            and _pin(value['source_manifest_sha256']) and _pin(value['merged_commit'], 40)
            and _pin(value['review_sha256']))


def _source_refs():
    return {'candidate_sha256': CANDIDATE_SHA256, 'inventory_sha256': INVENTORY_SHA256,
            'scope_sha256': SCOPE_SHA256, 'pi_final_sha256': PI_SHA256}


def validate_public_binding(value):
    """Pure closed-shape check, explicitly NOT an approval, merge or I/O capability."""
    fields = ('schema', 'scope_sha256', 'pi_final_sha256', 'source_ref', 'code_ref', 'normal_record_ref',
              'qualification_ref', 'root_allocation_ref', 'carrier_binding_sha256')
    if not _record(value, fields):
        return False
    source = value['source_ref']
    if not (_record(source, ('candidate_sha256', 'candidate_bytes', 'inventory_sha256'))
            and type(source['candidate_bytes']) is int and source['candidate_bytes'] == EXPECTED_INPUT_BYTES
            and type(source['candidate_sha256']) is str and source['candidate_sha256'] == CANDIDATE_SHA256
            and type(source['inventory_sha256']) is str and source['inventory_sha256'] == INVENTORY_SHA256):
        return False
    for name, keys in (
        ('normal_record_ref', ('row_sha256', 'application_receipt_sha256')),
        ('qualification_ref', ('receipt_sha256', 'disposition_sha256')),
        ('root_allocation_ref', ('request_sha256', 'invocation_binding_sha256')),
    ):
        item = value[name]
        if not _record(item, keys) or not all(_pin(item[key]) for key in keys):
            return False
    return (type(value['schema']) is str and value['schema'] == 'cxr.s01.blinded-format-public-binding/1'
            and type(value['scope_sha256']) is str and value['scope_sha256'] == SCOPE_SHA256
            and type(value['pi_final_sha256']) is str and value['pi_final_sha256'] == PI_SHA256
            and _code_ref(value['code_ref']) and _pin(value['carrier_binding_sha256']))


class _Scanner:
    """Iterative grammar, no JSON value tree; only active duplicate-key sets."""

    def __init__(self, raw):
        self.raw = raw
        self.i = 3 if raw.startswith(b'\xef\xbb\xbf') else 0
        self.counts = dict.fromkeys(KINDS, 0)
        self.nodes = 0
        self.keys = 0
        self.depth = 0
        self.stack = []

    def _space(self):
        while self.i < len(self.raw) and self.raw[self.i] in b' \t\n\r':
            self.i += 1

    def _node(self, kind):
        _require(self.nodes < MAX_NODES, 'NODE_LIMIT_REFUSED')
        self.nodes += 1
        self.counts[kind] += 1

    def _hex4(self):
        chunk = self.raw[self.i:self.i + 4]
        _require(len(chunk) == 4 and all(c in b'0123456789abcdefABCDEF' for c in chunk),
                 'JSON_SYNTAX_REFUSED')
        self.i += 4
        return int(chunk, 16)

    def _escaped(self):
        _require(self.i < len(self.raw), 'JSON_SYNTAX_REFUSED')
        char = self.raw[self.i]
        self.i += 1
        simple = {34: b'"', 92: b'\\', 47: b'/', 98: b'\b', 102: b'\f', 110: b'\n', 114: b'\r', 116: b'\t'}
        if char in simple:
            return simple[char]
        _require(char == 117, 'JSON_SYNTAX_REFUSED')
        point = self._hex4()
        if 0xD800 <= point <= 0xDBFF:
            _require(self.raw[self.i:self.i + 2] == b'\\u', 'JSON_SYNTAX_REFUSED')
            self.i += 2
            low = self._hex4()
            _require(0xDC00 <= low <= 0xDFFF, 'JSON_SYNTAX_REFUSED')
            point = 0x10000 + ((point - 0xD800) << 10) + low - 0xDC00
        _require(not 0xD800 <= point <= 0xDFFF, 'JSON_SYNTAX_REFUSED')
        return chr(point).encode('utf-8')

    def _string(self, key=False):
        self.i += 1  # opening quote, checked by caller
        size = 0
        decoded = bytearray() if key else None
        while self.i < len(self.raw):
            char = self.raw[self.i]
            self.i += 1
            if char == 34:
                return bytes(decoded) if key else None
            _require(char >= 32, 'JSON_SYNTAX_REFUSED')
            if char == 92:
                scalar = self._escaped()
            else:
                width = 1 if char < 128 else (2 if char < 224 else (3 if char < 240 else 4))
                scalar = self.raw[self.i - 1:self.i - 1 + width]
                self.i += width - 1  # complete strict UTF8 pass already validated these bytes
            _require(size + len(scalar) <= MAX_STRING_BYTES, 'STRING_LIMIT_REFUSED')
            size += len(scalar)
            if key:
                decoded.extend(scalar)
        raise FormatRefusal('JSON_SYNTAX_REFUSED')

    def _digits(self):
        start = self.i
        while self.i < len(self.raw) and 48 <= self.raw[self.i] <= 57:
            self.i += 1
        _require(self.i > start, 'JSON_SYNTAX_REFUSED')

    def _number(self):
        if self.raw[self.i] == 45:
            self.i += 1
        _require(self.i < len(self.raw), 'JSON_SYNTAX_REFUSED')
        if self.raw[self.i] == 48:
            self.i += 1
        else:
            _require(49 <= self.raw[self.i] <= 57, 'JSON_SYNTAX_REFUSED')
            self._digits()
        if self.i < len(self.raw) and self.raw[self.i] == 46:
            self.i += 1
            self._digits()
        if self.i < len(self.raw) and self.raw[self.i] in b'eE':
            self.i += 1
            if self.i < len(self.raw) and self.raw[self.i] in b'+-':
                self.i += 1
            self._digits()

    def _value(self):
        self._space()
        _require(self.i < len(self.raw), 'JSON_SYNTAX_REFUSED')
        char = self.raw[self.i]
        if char in (123, 91):
            _require(len(self.stack) < MAX_DEPTH, 'DEPTH_LIMIT_REFUSED')
            kind = 'object' if char == 123 else 'array'
            self._node(kind)
            self.stack.append([kind, 'first', set() if kind == 'object' else None])
            self.depth = max(self.depth, len(self.stack))
            self.i += 1
            return kind.upper()
        if char == 34:
            self._node('string')
            self._string()
            return 'STRING'
        for token, kind in ((b'true', 'boolean'), (b'false', 'boolean'), (b'null', 'null')):
            if self.raw.startswith(token, self.i):
                self._node(kind)
                self.i += len(token)
                return kind.upper()
        _require(char == 45 or 48 <= char <= 57, 'JSON_SYNTAX_REFUSED')
        self._node('number')
        self._number()
        return 'NUMBER'

    def _object(self, frame):
        state = frame[1]
        char = self.raw[self.i]
        if state in ('first', 'key'):
            if char == 125 and state == 'first':
                self.stack.pop()
                self.i += 1
                return
            _require(char == 34, 'JSON_SYNTAX_REFUSED')
            self._node('string')
            key = self._string(key=True)
            _require(key not in frame[2], 'DUPLICATE_KEY_REFUSED')
            frame[2].add(key)
            self.keys += 1
            frame[1] = 'colon'
        elif state == 'colon':
            _require(char == 58, 'JSON_SYNTAX_REFUSED')
            self.i += 1
            frame[1] = 'value'
        elif state == 'value':
            frame[1] = 'after'
            self._value()
        elif char == 125:
            self.stack.pop()
            self.i += 1
        else:
            _require(char == 44, 'JSON_SYNTAX_REFUSED')
            self.i += 1
            frame[1] = 'key'

    def _array(self, frame):
        char = self.raw[self.i]
        if frame[1] == 'first' and char == 93:
            self.stack.pop()
            self.i += 1
        elif frame[1] in ('first', 'value'):
            frame[1] = 'after'
            self._value()
        elif char == 93:
            self.stack.pop()
            self.i += 1
        else:
            _require(char == 44, 'JSON_SYNTAX_REFUSED')
            frame[1] = 'value'
            self.i += 1

    def run(self):
        root_kind = self._value()
        while self.stack:
            self._space()
            _require(self.i < len(self.raw), 'JSON_SYNTAX_REFUSED')
            frame = self.stack[-1]
            if frame[0] == 'object':
                self._object(frame)
            else:
                self._array(frame)
        self._space()
        _require(self.i == len(self.raw), 'TRAILING_CONTENT_REFUSED')
        return {'top_level_kind': root_kind, 'max_container_depth': self.depth,
                'syntax_node_totals': self.counts, 'object_key_occurrence_total': self.keys}


def scan_syntax(raw):
    """One bounded JSON grammar scan, returning no private diagnostic or partial count."""
    try:
        _require(type(raw) is bytes, 'REQUEST_REFUSED')
        _require(0 < len(raw) <= MAX_INPUT_BYTES, 'INPUT_BYTES_REFUSED')
        decoder = codecs.getincrementaldecoder('utf-8')('strict')
        for offset in range(0, len(raw), 4096):
            decoder.decode(raw[offset:offset + 4096], final=False)
        decoder.decode(b'', final=True)
        return {'tag': 'COMPLETE', 'data': _Scanner(raw).run()}
    except FormatRefusal as exc:
        return {'tag': 'REFUSED', 'code': exc.code}
    except UnicodeError:
        return {'tag': 'REFUSED', 'code': 'UTF8_REFUSED'}
    except MemoryError:
        return {'tag': 'REFUSED', 'code': 'RESOURCE_REFUSED'}
    except Exception:  # noqa: BLE001 - this boundary never exposes private exception content
        return {'tag': 'REFUSED', 'code': 'INTERNAL_REFUSED'}


def _stats_valid(value):
    if not _record(value, _STATS_FIELDS):
        return False
    kind = value['top_level_kind']
    depth = value['max_container_depth']
    counts = value['syntax_node_totals']
    keys = value['object_key_occurrence_total']
    if not (type(kind) is str and kind.lower() in KINDS and kind == kind.upper()
            and type(depth) is int and 0 <= depth <= MAX_DEPTH and type(keys) is int
            and 0 <= keys <= MAX_NODES and _record(counts, KINDS)
            and all(type(n) is int and 0 <= n <= MAX_NODES for n in counts.values())):
        return False
    total = sum(counts.values())
    containers = counts['object'] + counts['array']
    if not (1 <= total <= MAX_NODES and keys <= counts['string'] and keys <= total - keys - 1
            and (keys == 0 or counts['object'] >= 1)):
        return False
    if kind in ('OBJECT', 'ARRAY'):
        return counts[kind.lower()] >= 1 and 1 <= depth <= min(MAX_DEPTH, containers)
    return depth == 0 and keys == 0 and total == 1 and counts[kind.lower()] == 1


def _checks_valid(value):
    return (_record(value, _CHECK_FIELDS)
            and all(type(value[key]) is bool for key in _CHECK_FIELDS[:-1])
            and (value['refusal'] is None or type(value['refusal']) is str and value['refusal'] in REFUSALS))


def finalize_capsule(binding, outcome, checks):
    """Pure model construction, not an attestation of original or native execution."""
    _require(validate_public_binding(binding), 'AUTHORITY_NOT_BOUND')
    code = 'INTERNAL_REFUSED'
    data = None
    if (_record(outcome, ('tag', 'code')) and type(outcome['tag']) is str
            and outcome['tag'] == 'REFUSED'):
        if type(outcome['code']) is str and outcome['code'] in REFUSALS:
            code = outcome['code']
    elif (_record(outcome, ('tag', 'data')) and type(outcome['tag']) is str
          and outcome['tag'] == 'COMPLETE' and _stats_valid(outcome['data'])):
        code, data = None, outcome['data']
    valid_checks = _checks_valid(checks)
    if not valid_checks:
        code = 'INTERNAL_REFUSED'
    else:
        for key, refusal in (('source_digest_matches', 'SOURCE_DIGEST_REFUSED'),
                             ('source_unchanged', 'SOURCE_CUSTODY_REFUSED'),
                             ('code_unchanged', 'CODE_CUSTODY_REFUSED'),
                             ('delivery_ready', 'CAPSULE_DELIVERY_REFUSED')):
            if not checks[key]:
                code = refusal
        if checks['refusal'] is not None:
            code = checks['refusal']
    complete = code is None
    result = {'schema': 'cxr.s01.blinded-format-capsule/1', 'state': 'COMPLETE' if complete else 'REFUSED',
              'approved_source_and_inventory_refs': _source_refs(), 'reviewed_code_ref': dict(binding['code_ref']),
              'source_digest_matches': valid_checks and checks['source_digest_matches'],
              'source_unchanged': valid_checks and checks['source_unchanged'],
              'code_unchanged': valid_checks and checks['code_unchanged'], 'complete_consumption': complete,
              'top_level_kind': None, 'max_container_depth': None, 'syntax_node_totals': None,
              'object_key_occurrence_total': None, 'refusal': code, 'scientific_admission': False,
              'annotation_role_accepted': False, 'caller_activation': False}
    if complete:
        for key in _STATS_FIELDS:
            result[key] = dict(data[key]) if key == 'syntax_node_totals' else data[key]
    _require(validate_capsule(result), 'INTERNAL_REFUSED')
    return result


def validate_capsule(value):
    """Closed public shape/invariant check. Valid shape never authenticates a caller."""
    if not _record(value, _CAPSULE_FIELDS):
        return False
    refs = value['approved_source_and_inventory_refs']
    if not (_record(refs, _source_refs()) and all(type(v) is str for v in refs.values())
            and refs == _source_refs() and _code_ref(value['reviewed_code_ref'])):
        return False
    if not (type(value['schema']) is str and value['schema'] == 'cxr.s01.blinded-format-capsule/1'
            and type(value['state']) is str and value['state'] in ('COMPLETE', 'REFUSED')
            and all(type(value[key]) is bool for key in
                    ('source_digest_matches', 'source_unchanged', 'code_unchanged', 'complete_consumption'))
            and all(value[key] is False for key in
                    ('scientific_admission', 'annotation_role_accepted', 'caller_activation'))):
        return False
    if value['state'] == 'REFUSED':
        return (value['complete_consumption'] is False and type(value['refusal']) is str
                and value['refusal'] in REFUSALS and all(value[key] is None for key in _STATS_FIELDS))
    return (value['refusal'] is None and value['complete_consumption'] is True
            and all(value[key] is True for key in ('source_digest_matches', 'source_unchanged', 'code_unchanged'))
            and _stats_valid({key: value[key] for key in _STATS_FIELDS}))


def capsule_bytes(value):
    _require(validate_capsule(value), 'INTERNAL_REFUSED')
    raw = (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode('utf-8')
    _require(len(raw) <= MAX_CAPSULE_BYTES, 'CAPSULE_DELIVERY_REFUSED')
    return raw


def _linux_primitives():
    _require(sys.platform == 'linux' and all(type(getattr(os, name, None)) is int and getattr(os, name) > 0
                                           for name in ('O_DIRECTORY', 'O_NOFOLLOW', 'O_NONBLOCK', 'O_NOCTTY'))
             and callable(getattr(os, 'pread', None)), 'PLATFORM_REFUSED')


def _signature(info):
    return (info.st_dev, info.st_ino, info.st_mode, info.st_nlink, info.st_size,
            info.st_mtime_ns, info.st_ctime_ns)


def _regular(info):
    return stat.S_ISREG(info.st_mode)


def _components(parts):
    return (type(parts) is tuple and bool(parts) and all(
        type(part) is str and part not in ('', '.', '..') and '/' not in part and '\\' not in part
        and all(ord(c) >= 32 and ord(c) != 127 and not 0xD800 <= ord(c) <= 0xDFFF for c in part)
        for part in parts))


def _bounded_pread(fd, ceiling):
    """Caller first validates regular-file custody; never seek a shared offset."""
    _require(type(ceiling) is int and 0 <= ceiling <= MAX_INPUT_BYTES, 'INPUT_BYTES_REFUSED')
    chunks = []
    offset = 0
    while offset <= ceiling:
        try:
            chunk = os.pread(fd, min(65536, ceiling + 1 - offset), offset)
        except OSError:
            raise FormatRefusal('IO_REFUSED') from None
        if not chunk:
            break
        offset += len(chunk)
        _require(offset <= ceiling, 'INPUT_BYTES_REFUSED')
        chunks.append(chunk)
    return b''.join(chunks)


def _generated_parent(root_fd, parts):
    _require(_components(parts) and type(root_fd) is int and root_fd > 2, 'SOURCE_CUSTODY_REFUSED')
    _require(stat.S_ISDIR(os.fstat(root_fd).st_mode), 'SOURCE_CUSTODY_REFUSED')
    chain = [os.dup(root_fd)]
    try:
        for part in parts[:-1]:
            before = os.stat(part, dir_fd=chain[-1], follow_symlinks=False)
            _require(stat.S_ISDIR(before.st_mode), 'SOURCE_CUSTODY_REFUSED')
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=chain[-1])
            try:
                _require(_signature(os.fstat(child)) == _signature(before), 'SOURCE_CUSTODY_REFUSED')
            except BaseException:
                os.close(child)
                raise
            chain.append(child)
        return chain
    except BaseException:
        for held in reversed(chain):
            os.close(held)
        raise


def _generated_receipt(receipt):
    return (_record(receipt, ('bytes', 'sha256')) and type(receipt['bytes']) is int
            and 0 < receipt['bytes'] <= MAX_INPUT_BYTES and _pin(receipt['sha256'])
            and receipt['sha256'] != CANDIDATE_SHA256)


def _observe_generated(root_fd, parts, receipt):
    """INTERNAL generated fixture route; never select through CLI or publish as original.

    The caller owns a generated-only admitted directory. A receipt cannot carry
    the production digest. No original-mode opener/context/capability is provided.
    """
    _linux_primitives()
    _require(_generated_receipt(receipt), 'REQUEST_REFUSED')
    chain = []
    source = None
    try:
        chain = _generated_parent(root_fd, parts)
        identities = [_signature(os.fstat(fd)) for fd in chain]
        parent = chain[-1]
        before = os.stat(parts[-1], dir_fd=parent, follow_symlinks=False)
        _require(_regular(before) and before.st_size == receipt['bytes'], 'SOURCE_CUSTODY_REFUSED')
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_NOCTTY
        source = os.open(parts[-1], flags, dir_fd=parent)
        opened = os.fstat(source)
        identity = _signature(opened)
        _require(_regular(opened) and identity == _signature(before), 'SOURCE_CUSTODY_REFUSED')
        raw = _bounded_pread(source, receipt['bytes'])
        _require(len(raw) == receipt['bytes'], 'INPUT_BYTES_REFUSED')
        _require(hashlib.sha256(raw).hexdigest() == receipt['sha256'], 'SOURCE_DIGEST_REFUSED')
        outcome = scan_syntax(raw)
        after = _bounded_pread(source, receipt['bytes'])
        digest_matches = len(after) == receipt['bytes'] and hashlib.sha256(after).hexdigest() == receipt['sha256']
        chain_equal = all(_signature(os.fstat(fd)) == identities[i] for i, fd in enumerate(chain))
        edges_equal = all(_signature(os.stat(part, dir_fd=chain[i], follow_symlinks=False)) == identities[i + 1]
                          for i, part in enumerate(parts[:-1]))
        unchanged = (digest_matches and _signature(os.fstat(source)) == identity
                     and _signature(os.stat(parts[-1], dir_fd=parent, follow_symlinks=False)) == identity
                     and chain_equal and edges_equal)
        if not unchanged:
            outcome = {'tag': 'REFUSED', 'code': 'SOURCE_CUSTODY_REFUSED'}
        return {'generated_only': True, 'candidate_observation': False, 'generated_receipt': dict(receipt),
                'scan_outcome': outcome, 'custody_checks': {'source_digest_matches': digest_matches,
                'source_unchanged': unchanged, 'code_unchanged': False, 'delivery_ready': False,
                'refusal': None if unchanged else 'SOURCE_CUSTODY_REFUSED'}}
    except FormatRefusal:
        raise
    except OSError:
        raise FormatRefusal('IO_REFUSED') from None
    finally:
        if source is not None:
            os.close(source)
        for held in reversed(chain):
            os.close(held)


def _admin_object(raw, exact_depth):
    _require(type(raw) is bytes and 0 < len(raw) <= MAX_ADMIN_BYTES
             and not raw.startswith(b'\xef\xbb\xbf'), 'REQUEST_REFUSED')
    result = scan_syntax(raw)
    _require(result['tag'] == 'COMPLETE' and result['data']['top_level_kind'] == 'OBJECT'
             and result['data']['max_container_depth'] == exact_depth, 'REQUEST_REFUSED')
    try:
        return json.loads(raw.decode('utf-8'))  # bounded admin only; scanner rejected duplicate keys and non-JSON constants
    except Exception:  # noqa: BLE001 - no administrative input error can escape
        raise FormatRefusal('REQUEST_REFUSED') from None


def _request_shape(value, binding_sha256):
    if not (_record(value, ('schema', 'source_path', 'public_binding_sha256'))
            and type(value['schema']) is str and value['schema'] == 'cxr.s01.blinded-format-private-request/1'
            and _pin(value['public_binding_sha256']) and value['public_binding_sha256'] == binding_sha256):
        return False
    path = value['source_path']
    return type(path) is str and path.startswith('/') and _components(tuple(path[1:].split('/')))


def _fd_flags(fd):
    try:
        import fcntl  # Linux-only generated helper, not an import-time/native bootstrap
    except ImportError:
        raise FormatRefusal('PLATFORM_REFUSED') from None
    return fcntl.fcntl(fd, fcntl.F_GETFL)


def _result_shape(fd):
    _linux_primitives()
    _require(type(fd) is int and fd > 2, 'PRIVATE_CHANNEL_REFUSED')
    try:
        flags = _fd_flags(fd)
        info = os.fstat(fd)
        position = os.lseek(fd, 0, os.SEEK_CUR)
    except FormatRefusal:
        raise
    except OSError:
        raise FormatRefusal('PRIVATE_CHANNEL_REFUSED') from None
    _require(_regular(info) and info.st_size == 0 and flags & os.O_ACCMODE == os.O_WRONLY
             and not flags & os.O_APPEND and type(position) is int and position == 0,
             'PRIVATE_CHANNEL_REFUSED')


def _channel_shapes(binding_fd, request_fd, result_fd):
    _linux_primitives()
    fds = (binding_fd, request_fd, result_fd)
    _require(all(type(fd) is int and fd > 2 for fd in fds), 'PRIVATE_CHANNEL_REFUSED')
    try:
        infos = [os.fstat(fd) for fd in (*fds, 0, 1, 2)]
        identities = [(info.st_dev, info.st_ino) for info in infos]
        channels, standards = set(identities[:3]), set(identities[3:])
        _require(len(channels) == 3 and not channels & standards, 'PRIVATE_CHANNEL_REFUSED')
        for fd, info in zip((binding_fd, request_fd), infos[:2], strict=True):
            _require(_regular(info) and 0 < info.st_size <= MAX_ADMIN_BYTES
                     and _fd_flags(fd) & os.O_ACCMODE == os.O_RDONLY, 'PRIVATE_CHANNEL_REFUSED')
    except FormatRefusal:
        raise
    except OSError:
        raise FormatRefusal('PRIVATE_CHANNEL_REFUSED') from None
    _result_shape(result_fd)


def _accept_generated_request(binding_fd, request_fd, result_fd):
    """Accept close responsibility only for an eligible caller-transferred request FD."""
    _linux_primitives()
    _require(type(request_fd) is int and request_fd > 2 and not any(
        type(fd) is int and request_fd == fd for fd in (binding_fd, result_fd)),
        'PRIVATE_CHANNEL_REFUSED')
    try:
        info = os.fstat(request_fd)
        flags = _fd_flags(request_fd)
    except FormatRefusal:
        raise
    except OSError:
        raise FormatRefusal('PRIVATE_CHANNEL_REFUSED') from None
    _require(_regular(info) and 0 < info.st_size <= MAX_ADMIN_BYTES
             and flags & os.O_ACCMODE == os.O_RDONLY, 'PRIVATE_CHANNEL_REFUSED')


def _read_generated_channels(binding_fd, request_fd, result_fd):
    """Close the GENERATED request once after eligible ownership acceptance.

    Before acceptance the caller keeps ownership. After it, every later refusal
    closes only that request; binding/result remain caller-owned. This does not
    authenticate any original object or confer an original-read capability.
    """
    _accept_generated_request(binding_fd, request_fd, result_fd)
    try:
        _channel_shapes(binding_fd, request_fd, result_fd)
        public_raw = _bounded_pread(binding_fd, MAX_ADMIN_BYTES)
        public = _admin_object(public_raw, 2)
        _require(validate_public_binding(public), 'AUTHORITY_NOT_BOUND')
        request = _admin_object(_bounded_pread(request_fd, MAX_ADMIN_BYTES), 1)
        _require(_request_shape(request, hashlib.sha256(public_raw).hexdigest()), 'REQUEST_REFUSED')
        return public, request
    except FormatRefusal:
        raise
    except OSError:
        raise FormatRefusal('PRIVATE_CHANNEL_REFUSED') from None
    finally:
        try:
            os.close(request_fd)
        except OSError:
            raise FormatRefusal('PRIVATE_CHANNEL_REFUSED') from None


def _write_generated_result(fd, raw):
    """Internal owned generated regular-file sink; never a production transport."""
    _require(type(raw) is bytes and 0 < len(raw) <= MAX_CAPSULE_BYTES, 'CAPSULE_DELIVERY_REFUSED')
    _result_shape(fd)
    offset = 0
    try:
        while offset < len(raw):
            written = os.write(fd, raw[offset:])
            _require(type(written) is int and 0 < written <= len(raw) - offset, 'CAPSULE_DELIVERY_REFUSED')
            offset += written
    except OSError:
        raise FormatRefusal('CAPSULE_DELIVERY_REFUSED') from None


def _generated_carrier_model(predicates):
    """Pure requirements model. Does not inspect environment, origins, rlimits or engine."""
    return (_record(predicates, _CARRIER_PREDICATES)
            and all(predicates[name] is True for name in _CARRIER_PREDICATES))
