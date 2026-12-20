"""S01a generated controls: authored only; no original carrier is qualified here."""

import copy
import hashlib
import json
import mmap
import os
import stat
import sys
from types import SimpleNamespace

import pytest

from cxr_audit.data import blinded_format as bf


def binding():
    return {
        "schema": "cxr.s01.blinded-format-public-binding/1",
        "scope_sha256": bf.SCOPE_SHA256,
        "pi_final_sha256": bf.PI_SHA256,
        "source_ref": {"candidate_sha256": bf.CANDIDATE_SHA256, "candidate_bytes": bf.EXPECTED_INPUT_BYTES,
                       "inventory_sha256": bf.INVENTORY_SHA256},
        "code_ref": {"source_manifest_sha256": "a" * 64, "merged_commit": "b" * 40, "review_sha256": "c" * 64},
        "normal_record_ref": {"row_sha256": "d" * 64, "application_receipt_sha256": "e" * 64},
        "qualification_ref": {"receipt_sha256": "f" * 64, "disposition_sha256": "1" * 64},
        "root_allocation_ref": {"request_sha256": "2" * 64, "invocation_binding_sha256": "3" * 64},
        "carrier_binding_sha256": "4" * 64,
    }


def checks(**changes):
    value = {"source_digest_matches": True, "source_unchanged": True, "code_unchanged": True,
             "delivery_ready": True, "refusal": None}
    value.update(changes)
    return value


def refused(raw, code):
    result = bf.scan_syntax(raw)
    assert result == {"tag": "REFUSED", "code": code}
    capsule = bf.finalize_capsule(binding(), result, checks())
    assert bf.validate_capsule(capsule)
    assert capsule["state"] == "REFUSED"
    assert capsule["complete_consumption"] is False
    for name in ("top_level_kind", "max_container_depth", "syntax_node_totals", "object_key_occurrence_total"):
        assert capsule[name] is None
    return capsule


@pytest.mark.parametrize(("raw", "kind"), [
    (b'null', 'NULL'), (b'true', 'BOOLEAN'), (b'false', 'BOOLEAN'), (b'0', 'NUMBER'),
    (b'-12.34e+56', 'NUMBER'), (b'""', 'STRING'), (b'{}', 'OBJECT'), (b'[]', 'ARRAY'),
])
def test_root_kinds_are_syntax_only(raw, kind):
    outcome = bf.scan_syntax(raw)
    assert outcome["tag"] == "COMPLETE"
    data = outcome["data"]
    assert data["top_level_kind"] == kind
    assert sum(data["syntax_node_totals"].values()) == 1
    assert data["max_container_depth"] == (1 if kind in ('OBJECT', 'ARRAY') else 0)
    capsule = bf.finalize_capsule(binding(), outcome, checks())
    assert bf.validate_capsule(capsule)
    assert len(capsule) == 16
    assert all(capsule[name] is False for name in
               ('scientific_admission', 'annotation_role_accepted', 'caller_activation'))


def test_keys_count_once_as_strings_and_booleans_are_pooled():
    raw = b'{"generated":[true,false,null,2,"value",{}]}'
    data = bf.scan_syntax(raw)["data"]
    assert data == {"top_level_kind": "OBJECT", "max_container_depth": 3,
                    "syntax_node_totals": {"object": 2, "array": 1, "string": 2, "number": 1, "boolean": 2, "null": 1},
                    "object_key_occurrence_total": 1}
    assert set(data["syntax_node_totals"]) == set(bf.KINDS)


@pytest.mark.parametrize("raw", [b' \r\n\t{}\t\r\n ', b'\xef\xbb\xbf{}', b'{}'])
def test_whitespace_and_initial_optional_bom(raw):
    assert bf.scan_syntax(raw)["tag"] == 'COMPLETE'


@pytest.mark.parametrize("raw", [b'', b' ', b'\xef\xbb\xbf', b'\xef\xbb\xbf\xef\xbb\xbf{}',
                                 b' \xef\xbb\xbf{}', b'\xff', b'"\xc0\x80"', b'"\xed\xa0\x80"',
                                 b'"\xf4\x90\x80\x80"', b'"\xc2"', b'\xff\xfe{\x00}'])
def test_encoding_or_empty_refuses_without_any_stats(raw):
    result = bf.scan_syntax(raw)
    assert result["tag"] == 'REFUSED'
    assert set(result) == {'tag', 'code'}


@pytest.mark.parametrize("raw", [b'{a:0}', b"{'a':0}", b'{"a" 0}', b'[1,]', b'{"a":0,}', b'[1 2]',
                                 b'NaN', b'Infinity', b'-Infinity', b'/*x*/{}', b'//x\n{}', b'+1',
                                 b'01', b'1.', b'1e', b'1e+', b'"\\x41"', b'"\\u0xyz"',
                                 b'"\\ud800"', b'"\\udc00"', b'"\\udc00\\ud800"', b'"\x00"'])
def test_invalid_json_profile_refuses(raw):
    assert bf.scan_syntax(raw)["tag"] == 'REFUSED'


@pytest.mark.parametrize("raw", [b'{}{}', b'0\n0', b'null#x', b'[]\xc2\xa0'])
def test_trailing_content_has_no_partial_capsule(raw):
    refused(raw, 'TRAILING_CONTENT_REFUSED')


@pytest.mark.parametrize("raw", [b'{"a":0,"a":1}', b'{"a":0,"\\u0061":1}',
                                 b'{"x":{"a":0,"a":1}}',
                                 '{"\U0001f600":0,"\\ud83d\\ude00":1}'.encode()])
def test_decoded_duplicate_keys_refuse(raw):
    refused(raw, 'DUPLICATE_KEY_REFUSED')


def test_scopes_case_and_unicode_normalization_are_not_collapsed():
    raw = '{"A":0,"a":1,"é":2,"e\\u0301":3,"x":{"a":4},"y":{"a":5}}'.encode()
    assert bf.scan_syntax(raw)["tag"] == 'COMPLETE'


def test_escapes_scalar_pairs_and_no_numeric_conversion():
    raw = b'["\\\"\\\\\\/\\b\\f\\n\\r\\t\\u0000\\ud83d\\ude00",1e999999999999]'
    assert bf.scan_syntax(raw)["tag"] == 'COMPLETE'
    assert bf.scan_syntax(b'1' * 10000)["data"]["syntax_node_totals"]["number"] == 1


def test_depth_limit_before_extra_frame():
    assert bf.scan_syntax(b'[' * 32 + b'0' + b']' * 32)["tag"] == 'COMPLETE'
    refused(b'[' * 33 + b'0' + b']' * 33, 'DEPTH_LIMIT_REFUSED')


def test_real_node_limit_including_root():
    raw = b'[' + b'0,' * (bf.MAX_NODES - 2) + b'0]'
    assert sum(bf.scan_syntax(raw)["data"]["syntax_node_totals"].values()) == bf.MAX_NODES
    refused(raw[:-1] + b',0]', 'NODE_LIMIT_REFUSED')


@pytest.mark.parametrize("key", [False, True])
def test_exact_decoded_string_limit_and_next_byte(key):
    def document(size):
        quoted = b'"' + b'x' * size + b'"'
        return b'{' + quoted + b':0}' if key else quoted
    assert bf.scan_syntax(document(bf.MAX_STRING_BYTES))["tag"] == 'COMPLETE'
    refused(document(bf.MAX_STRING_BYTES + 1), 'STRING_LIMIT_REFUSED')


def test_multibyte_escape_width_and_input_ceiling():
    raw = b'"' + b'\\u0800' * (bf.MAX_STRING_BYTES // 3) + b'"'
    assert bf.scan_syntax(raw)["tag"] == 'COMPLETE'
    refused(raw[:-1] + b'\\u0800"', 'STRING_LIMIT_REFUSED')
    assert bf.scan_syntax(b'0' + b' ' * (bf.MAX_INPUT_BYTES - 1))["tag"] == 'COMPLETE'
    refused(b'0' + b' ' * bf.MAX_INPUT_BYTES, 'INPUT_BYTES_REFUSED')


def test_non_exact_byte_object_is_not_traversed():
    class Trap:
        def __getattribute__(self, name):
            raise AssertionError('GENERATED_CANARY')
    class ByteSubclass(bytes):
        pass
    for raw in (Trap(), ByteSubclass(b'{}'), bytearray(b'{}'), memoryview(b'{}')):
        refused(raw, 'REQUEST_REFUSED')


@pytest.mark.parametrize("mutation", ['extra', 'pin', 'bool_bytes', 'nested_extra', 'missing'])
def test_binding_is_only_closed_shape_not_authority(mutation):
    value = binding()
    if mutation == 'extra':
        value['approved'] = True
    elif mutation == 'pin':
        value['scope_sha256'] = '0' * 64
    elif mutation == 'bool_bytes':
        value['source_ref']['candidate_bytes'] = True
    elif mutation == 'nested_extra':
        value['code_ref']['source_path'] = 'GENERATED_CANARY'
    else:
        del value['normal_record_ref']
    assert not bf.validate_public_binding(value)
    with pytest.raises(bf.FormatRefusal, match='^AUTHORITY_NOT_BOUND$'):
        bf.finalize_capsule(value, bf.scan_syntax(b'{}'), checks())


@pytest.mark.parametrize(("change", "code"), [
    ({'source_digest_matches': False}, 'SOURCE_DIGEST_REFUSED'),
    ({'source_unchanged': False}, 'SOURCE_CUSTODY_REFUSED'),
    ({'code_unchanged': False}, 'CODE_CUSTODY_REFUSED'),
    ({'delivery_ready': False}, 'CAPSULE_DELIVERY_REFUSED'),
    ({'refusal': 'IO_REFUSED'}, 'IO_REFUSED'),
])
def test_postcheck_overrides_complete_and_discards_all_statistics(change, code):
    capsule = bf.finalize_capsule(binding(), bf.scan_syntax(b'{"GENERATED_CANARY":true}'), checks(**change))
    assert capsule['state'] == 'REFUSED' and capsule['refusal'] == code
    assert all(capsule[key] is None for key in
               ('top_level_kind', 'max_container_depth', 'syntax_node_totals', 'object_key_occurrence_total'))
    assert b'GENERATED_CANARY' not in bf.capsule_bytes(capsule)


@pytest.mark.parametrize("fault", ['true_false', 'key_without_object', 'wrong_root', 'bool_counter',
                                   'extra', 'partial_refusal', 'bad_code'])
def test_capsule_complete_and_refusal_invariants(fault):
    capsule = bf.finalize_capsule(binding(), bf.scan_syntax(b'{"x":0}'), checks())
    if fault == 'true_false':
        capsule['syntax_node_totals']['true'] = 1
    elif fault == 'key_without_object':
        capsule['top_level_kind'] = 'ARRAY'
        capsule['syntax_node_totals'].update(object=0, array=1)
    elif fault == 'wrong_root':
        capsule['top_level_kind'] = 'ARRAY'
    elif fault == 'bool_counter':
        capsule['syntax_node_totals']['number'] = True
    elif fault == 'extra':
        capsule['path'] = 'GENERATED_CANARY'
    elif fault == 'partial_refusal':
        capsule['state'] = 'REFUSED'
        capsule['refusal'] = 'IO_REFUSED'
        capsule['complete_consumption'] = False
    else:
        capsule['reviewed_code_ref']['merged_commit'] = 'not-a-pin'
    assert not bf.validate_capsule(capsule)


def test_unknown_exception_and_nonrecord_outcome_do_not_leak():
    result = bf.finalize_capsule(binding(), {'exception': 'GENERATED_CANARY'}, checks())
    assert result['refusal'] == 'INTERNAL_REFUSED'
    assert 'GENERATED_CANARY' not in bf.capsule_bytes(result).decode()
    refused(b'{"GENERATED_CANARY":', 'JSON_SYNTAX_REFUSED')


@pytest.mark.parametrize("argv", [[], ['--help'], ['--private-request-fd', '999'],
                                  ['--public-binding-fd', '4', '--result-fd', '5'],
                                  ['--unknown=GENERATED_CANARY']])
def test_cli_always_refuses_before_argparse_or_any_descriptor_io(argv, monkeypatch, capsys):
    from cxr_audit import cli
    def trap(*args, **kwargs):
        raise AssertionError('IO_OR_PARSER_MUST_NOT_RUN')
    monkeypatch.setattr(cli, 'build_parser', trap)
    monkeypatch.setattr(os, 'open', trap)
    monkeypatch.setattr(os, 'stat', trap)
    monkeypatch.setattr(os, 'fstat', trap)
    monkeypatch.setattr(os, 'pread', trap, raising=False)
    monkeypatch.setattr(os, 'write', trap)
    assert cli.main(['s01-blinded-format', *argv]) == 2
    captured = capsys.readouterr()
    assert captured.out == ''
    assert captured.err == 'S01 blinded format: original capability unbound.\n'


def test_cli_none_argv_and_global_help_stub(monkeypatch, capsys):
    from cxr_audit import cli
    original_parser = cli.build_parser
    def trap(*args, **kwargs):
        raise AssertionError('IO_OR_PARSER_MUST_NOT_RUN')
    with monkeypatch.context() as bound:
        bound.setattr(cli, 'build_parser', trap)
        for name in ('open', 'stat', 'fstat', 'pread', 'write', 'read', 'lstat', 'dup'):
            bound.setattr(os, name, trap, raising=False)
        bound.setattr(cli.sys, 'argv', ['program', 's01-blinded-format', 'GENERATED_CANARY'])
        assert cli.main() == 2
        captured = capsys.readouterr()
        assert captured.out == ''
        assert captured.err == 'S01 blinded format: original capability unbound.\n'
    assert 's01-blinded-format' in original_parser().format_help()


LINUX = pytest.mark.skipif(os.name != 'posix' or not hasattr(os, 'O_NOFOLLOW'), reason='Linux generated custody')


@LINUX
def test_generated_source_held_bytes_receipt_and_no_candidate_claim(tmp_path):
    (tmp_path / 'nested').mkdir()
    raw = b'{"GENERATED_CANARY":[true,false]}'
    (tmp_path / 'nested' / 'leaf').write_bytes(raw)
    root = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        receipt = {'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}
        result = bf._observe_generated(root, ('nested', 'leaf'), receipt)
        assert result['generated_only'] is True and result['candidate_observation'] is False
        assert result['scan_outcome']['tag'] == 'COMPLETE'
        assert result['custody_checks']['source_unchanged'] is True
        assert result['generated_receipt'] == receipt
        assert 'capsule' not in result
        assert 'GENERATED_CANARY' not in json.dumps(result)
    finally:
        os.close(root)


@LINUX
@pytest.mark.parametrize("parts", [('',), ('.',), ('..',), ('a/b',), ('/leaf',), ('leaf/',)])
def test_generated_components_never_escape_held_root(parts, tmp_path):
    root = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with pytest.raises(bf.FormatRefusal, match='^SOURCE_CUSTODY_REFUSED$'):
            bf._observe_generated(root, parts, {'bytes': 1, 'sha256': 'a' * 64})
    finally:
        os.close(root)


@LINUX
def test_writerless_fifo_and_symlink_precheck_never_open_leaf(tmp_path, monkeypatch):
    os.mkfifo(tmp_path / 'fifo')
    (tmp_path / 'target').write_bytes(b'0')
    (tmp_path / 'link').symlink_to('target')
    root = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    real_open = os.open
    def guarded_open(path, flags, **kwargs):
        assert path not in ('fifo', 'link')
        return real_open(path, flags, **kwargs)
    monkeypatch.setattr(os, 'open', guarded_open)
    try:
        for leaf in ('fifo', 'link'):
            with pytest.raises(bf.FormatRefusal, match='^SOURCE_CUSTODY_REFUSED$'):
                bf._observe_generated(root, (leaf,), {'bytes': 1, 'sha256': 'a' * 64})
    finally:
        os.close(root)


@LINUX
def test_raced_in_fifo_uses_nonblock_and_immediate_fstat(tmp_path, monkeypatch):
    (tmp_path / 'leaf').write_bytes(b'0')
    root = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    real_open = os.open
    def race(path, flags, **kwargs):
        if path == 'leaf':
            assert flags & os.O_NONBLOCK and flags & os.O_NOCTTY and flags & os.O_NOFOLLOW
            (tmp_path / 'leaf').unlink()
            os.mkfifo(tmp_path / 'leaf')
        return real_open(path, flags, **kwargs)
    monkeypatch.setattr(os, 'open', race)
    try:
        with pytest.raises(bf.FormatRefusal, match='^SOURCE_CUSTODY_REFUSED$'):
            bf._observe_generated(root, ('leaf',), {'bytes': 1, 'sha256': 'a' * 64})
    finally:
        os.close(root)


@LINUX
def test_generated_postparse_drift_cannot_restore_success(tmp_path, monkeypatch):
    leaf = tmp_path / 'leaf'
    raw = b'0'
    leaf.write_bytes(raw)
    root = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    real_scan = bf.scan_syntax
    def drift(buffer):
        outcome = real_scan(buffer)
        leaf.write_bytes(b'1')
        return outcome
    monkeypatch.setattr(bf, 'scan_syntax', drift)
    try:
        result = bf._observe_generated(root, ('leaf',), {'bytes': 1, 'sha256': hashlib.sha256(raw).hexdigest()})
        assert result['scan_outcome'] == {'tag': 'REFUSED', 'code': 'SOURCE_CUSTODY_REFUSED'}
        assert not result['custody_checks']['source_unchanged']
    finally:
        os.close(root)


def test_missing_positive_primitive_refuses(monkeypatch):
    monkeypatch.setattr(os, 'O_NOFOLLOW', 0, raising=False)
    with pytest.raises(bf.FormatRefusal, match='^PLATFORM_REFUSED$'):
        bf._linux_primitives()


@LINUX
def test_pread_has_fixed_offsets_and_never_uses_shared_seek(tmp_path, monkeypatch):
    path = tmp_path / 'input'
    path.write_bytes(b'012345')
    fd = os.open(path, os.O_RDONLY)
    try:
        os.lseek(fd, 4, os.SEEK_SET)
        assert bf._bounded_pread(fd, 6) == b'012345'
        assert os.lseek(fd, 0, os.SEEK_CUR) == 4
        with pytest.raises(bf.FormatRefusal, match='^INPUT_BYTES_REFUSED$'):
            bf._bounded_pread(fd, 5)
    finally:
        os.close(fd)


@pytest.mark.parametrize("raw", [b'{"x":0,"x":1}', b'{"x":NaN}', b'{"x":"\\ud800"}',
                                 b'\xef\xbb\xbf{}', b'{}{}'])
def test_administrative_wire_rejects_nonclosed_json(raw):
    with pytest.raises(bf.FormatRefusal, match='^REQUEST_REFUSED$'):
        bf._admin_object(raw, 1)


def test_administrative_exact_depth_and_private_request_shape():
    raw = json.dumps(binding()).encode()
    assert bf._admin_object(raw, 2) == binding()
    with pytest.raises(bf.FormatRefusal, match='^REQUEST_REFUSED$'):
        bf._admin_object(raw, 1)
    digest = hashlib.sha256(raw).hexdigest()
    request = {'schema': 'cxr.s01.blinded-format-private-request/1', 'source_path': '/generated/leaf',
               'public_binding_sha256': digest}
    assert bf._request_shape(request, digest)
    for path in ('/generated/../leaf', '/generated//leaf', '/generated/leaf/', 'relative', '/a\x00b'):
        request['source_path'] = path
        assert not bf._request_shape(request, digest)


@LINUX
def test_channel_identity_alias_and_pipe_are_refused(tmp_path, monkeypatch):
    paths = [tmp_path / name for name in ('binding', 'request', 'result')]
    paths[0].write_bytes(json.dumps(binding()).encode())
    paths[1].write_bytes(b'{}')
    paths[2].write_bytes(b'')
    fds = [os.open(paths[0], os.O_RDONLY), os.open(paths[1], os.O_RDONLY), os.open(paths[2], os.O_WRONLY)]
    alias = os.dup(fds[0])
    read_end, write_end = os.pipe()
    real_fstat = os.fstat
    def standards(fd):
        return SimpleNamespace(st_dev=-1, st_ino=0) if fd in (0, 1, 2) else real_fstat(fd)
    monkeypatch.setattr(os, 'fstat', standards)
    try:
        assert bf._channel_shapes(*fds) is None  # unrelated prerequisites admissible
        with pytest.raises(bf.FormatRefusal, match='^PRIVATE_CHANNEL_REFUSED$'):
            bf._channel_shapes(fds[0], alias, fds[2])
        with pytest.raises(bf.FormatRefusal, match='^PRIVATE_CHANNEL_REFUSED$'):
            bf._channel_shapes(read_end, fds[1], fds[2])
    finally:
        for fd in (*fds, alias, read_end, write_end):
            os.close(fd)


def test_result_short_writes_and_zero_error_consumption(monkeypatch):
    monkeypatch.setattr(bf, '_result_shape', lambda fd: None)
    chunks = []
    def short(fd, raw):
        chunks.append(raw[:2])
        return min(2, len(raw))
    monkeypatch.setattr(os, 'write', short)
    bf._write_generated_result(99, b'abcdef')
    assert b''.join(chunks) == b'abcdef'
    for mode in ('zero', 'error'):
        calls = []
        def failed(fd, raw, calls=calls, mode=mode):
            calls.append(1)
            if mode == 'error':
                raise BrokenPipeError('GENERATED_CANARY')
            return 0
        monkeypatch.setattr(os, 'write', failed)
        with pytest.raises(bf.FormatRefusal, match='^CAPSULE_DELIVERY_REFUSED$'):
            bf._write_generated_result(99, b'x')
        assert calls == [1]


def test_native_privacy_and_core_environment_predicates_are_models_only():
    model = {name: True for name in bf._CARRIER_PREDICATES}
    assert bf._generated_carrier_model(model)
    for name in model:
        changed = copy.copy(model)
        changed[name] = False
        assert not bf._generated_carrier_model(changed)
    assert not bf._generated_carrier_model({**model, 'actual_native_qualified': True})


def test_inert_device_and_descriptor_model_identity():
    info = SimpleNamespace(st_dev=1, st_ino=2, st_mode=stat.S_IFCHR, st_nlink=1, st_size=0,
                           st_mtime_ns=0, st_ctime_ns=0)
    assert not bf._regular(info)
    assert bf._signature(info)[:2] == (1, 2)


@LINUX
def test_generated_request_fd_ownership_and_regular_output(tmp_path, monkeypatch):
    public_raw = json.dumps(binding()).encode()
    request = {'schema': 'cxr.s01.blinded-format-private-request/1', 'source_path': '/generated/leaf',
               'public_binding_sha256': hashlib.sha256(public_raw).hexdigest()}
    (tmp_path / 'binding').write_bytes(public_raw)
    (tmp_path / 'request').write_bytes(json.dumps(request).encode())
    (tmp_path / 'result').write_bytes(b'')
    public_fd = os.open(tmp_path / 'binding', os.O_RDONLY)
    request_fd = os.open(tmp_path / 'request', os.O_RDONLY)
    result_fd = os.open(tmp_path / 'result', os.O_WRONLY)
    real_fstat = os.fstat
    def model_standards(fd):
        if fd in (0, 1, 2):
            return SimpleNamespace(st_dev=-1, st_ino=fd)
        return real_fstat(fd)
    monkeypatch.setattr(os, 'fstat', model_standards)
    try:
        assert bf._read_generated_channels(public_fd, request_fd, result_fd) == (binding(), request)
        with pytest.raises(OSError):
            real_fstat(request_fd)  # ownership transferred; no source was opened
        capsule = bf.finalize_capsule(binding(), bf.scan_syntax(b'{}'), checks())
        raw = bf.capsule_bytes(capsule)
        bf._write_generated_result(result_fd, raw)
        assert (tmp_path / 'result').read_bytes() == raw
        with pytest.raises(bf.FormatRefusal, match='^PRIVATE_CHANNEL_REFUSED$'):
            bf._write_generated_result(result_fd, raw)  # nonempty sink, no overwrite/append/retry
    finally:
        os.close(public_fd)
        os.close(result_fd)


@LINUX
@pytest.mark.parametrize("flags", [os.O_RDONLY, os.O_RDWR, os.O_WRONLY | os.O_APPEND])
def test_result_direction_and_append_mode_refused(tmp_path, flags):
    path = tmp_path / 'result'
    path.write_bytes(b'')
    fd = os.open(path, flags)
    try:
        with pytest.raises(bf.FormatRefusal, match='^PRIVATE_CHANNEL_REFUSED$'):
            bf._result_shape(fd)
    finally:
        os.close(fd)


@LINUX
def test_parent_replacement_is_not_mistaken_for_held_path(tmp_path, monkeypatch):
    (tmp_path / 'parent').mkdir()
    raw = b'0'
    (tmp_path / 'parent' / 'leaf').write_bytes(raw)
    root = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    real_scan = bf.scan_syntax
    def replace(buffer):
        outcome = real_scan(buffer)
        (tmp_path / 'parent').rename(tmp_path / 'kept')
        (tmp_path / 'parent').mkdir()
        (tmp_path / 'parent' / 'leaf').write_bytes(raw)
        return outcome
    monkeypatch.setattr(bf, 'scan_syntax', replace)
    try:
        result = bf._observe_generated(root, ('parent', 'leaf'),
                                       {'bytes': 1, 'sha256': hashlib.sha256(raw).hexdigest()})
        assert result['scan_outcome'] == {'tag': 'REFUSED', 'code': 'SOURCE_CUSTODY_REFUSED'}
    finally:
        os.close(root)


def test_opaque_tag_never_calls_equality_or_exports_exception():
    class Trap:
        def __eq__(self, other):
            raise AssertionError('GENERATED_CANARY')
    capsule = bf.finalize_capsule(binding(), {'tag': Trap(), 'data': {}}, checks())
    assert capsule['refusal'] == 'INTERNAL_REFUSED'
    assert 'GENERATED_CANARY' not in bf.capsule_bytes(capsule).decode()


def test_admin_byte_ceiling_and_candidate_digest_cannot_be_generated_receipt():
    with pytest.raises(bf.FormatRefusal, match='^REQUEST_REFUSED$'):
        bf._admin_object(b'{}' + b' ' * bf.MAX_ADMIN_BYTES, 1)
    assert not bf._generated_receipt({'bytes': bf.EXPECTED_INPUT_BYTES, 'sha256': bf.CANDIDATE_SHA256})
    assert not bf._generated_receipt({'bytes': True, 'sha256': 'a' * 64})


# Root selected corrections: all additional controls remain AUTHORED_NOT_RUN.
def _model_standard_identities(monkeypatch):
    real_fstat = os.fstat
    def standards(fd):
        return SimpleNamespace(st_dev=-1, st_ino=0) if fd in (0, 1, 2) else real_fstat(fd)
    monkeypatch.setattr(os, 'fstat', standards)
    return real_fstat


def _generated_channels(tmp_path, public_raw=None, request_raw=None, result_raw=b''):
    public_raw = json.dumps(binding()).encode() if public_raw is None else public_raw
    if request_raw is None:
        request_raw = json.dumps({
            'schema': 'cxr.s01.blinded-format-private-request/1',
            'source_path': '/generated/leaf',
            'public_binding_sha256': hashlib.sha256(public_raw).hexdigest(),
        }).encode()
    paths = [tmp_path / name for name in ('binding', 'request', 'result')]
    for path, raw in zip(paths, (public_raw, request_raw, result_raw), strict=True):
        path.write_bytes(raw)
    return paths, [os.open(paths[0], os.O_RDONLY), os.open(paths[1], os.O_RDONLY),
                   os.open(paths[2], os.O_WRONLY)]


def _close_generated_fds(fds):
    for fd in fds:
        try:
            os.close(fd)
        except OSError:
            pass  # the request may already have been consumed once by the subject


@LINUX
@pytest.mark.parametrize('offset', [1, bf.MAX_CAPSULE_BYTES + 1])
def test_empty_displaced_result_refuses_before_any_write(tmp_path, monkeypatch, offset):
    path = tmp_path / 'result'
    path.write_bytes(b'')
    fd = os.open(path, os.O_WRONLY)
    try:
        os.lseek(fd, offset, os.SEEK_SET)
        def forbidden(*args):
            raise AssertionError('WRITE_BEFORE_POSITION_ADMISSION')
        monkeypatch.setattr(os, 'write', forbidden)
        with pytest.raises(bf.FormatRefusal, match='^PRIVATE_CHANNEL_REFUSED$'):
            bf._write_generated_result(fd, b'{}')
        assert path.read_bytes() == b''
        assert os.lseek(fd, 0, os.SEEK_CUR) == offset
    finally:
        os.close(fd)


@LINUX
@pytest.mark.parametrize(('fault', 'code'), [
    ('binding_shape', 'AUTHORITY_NOT_BOUND'), ('binding_json', 'REQUEST_REFUSED'),
    ('request_json', 'REQUEST_REFUSED'), ('request_shape', 'REQUEST_REFUSED'),
    ('result_nonempty', 'PRIVATE_CHANNEL_REFUSED'), ('binding_oversize', 'PRIVATE_CHANNEL_REFUSED'),
])
def test_transferred_request_closes_once_on_every_later_refusal(tmp_path, monkeypatch, fault, code):
    public = binding()
    if fault == 'binding_shape':
        del public['normal_record_ref']
    public_raw = b'{' if fault == 'binding_json' else json.dumps(public).encode()
    if fault == 'binding_oversize':
        public_raw = b' ' * (bf.MAX_ADMIN_BYTES + 1)
    request_raw = b'{' if fault == 'request_json' else b'{}' if fault == 'request_shape' else None
    paths, fds = _generated_channels(
        tmp_path, public_raw, request_raw, b'x' if fault == 'result_nonempty' else b'')
    real_fstat = _model_standard_identities(monkeypatch)
    real_close = os.close
    calls = []
    def close_once(fd):
        calls.append(fd)
        return real_close(fd)
    def no_source(*args, **kwargs):
        raise AssertionError('NO_SOURCE_OPEN_DURING_ADMIN_REFUSAL')
    monkeypatch.setattr(os, 'close', close_once)
    monkeypatch.setattr(os, 'open', no_source)
    try:
        with pytest.raises(bf.FormatRefusal, match='^' + code + '$'):
            bf._read_generated_channels(*fds)
        assert calls == [fds[1]]
        with pytest.raises(OSError):
            real_fstat(fds[1])
        real_fstat(fds[0])
        real_fstat(fds[2])
        assert paths[2].read_bytes() == (b'x' if fault == 'result_nonempty' else b'')
    finally:
        for fd in (fds[0], fds[2]):
            real_close(fd)


@LINUX
def test_request_same_descriptor_is_not_accepted_or_closed(tmp_path, monkeypatch):
    _, fds = _generated_channels(tmp_path)
    real_fstat = _model_standard_identities(monkeypatch)
    try:
        with pytest.raises(bf.FormatRefusal, match='^PRIVATE_CHANNEL_REFUSED$'):
            bf._read_generated_channels(fds[0], fds[0], fds[2])
        for fd in fds:
            real_fstat(fd)  # ownership was not accepted, so all remain caller-owned
    finally:
        _close_generated_fds(fds)


@LINUX
def test_standards_can_alias_but_channels_cannot_alias_any_standard(tmp_path, monkeypatch):
    _, fds = _generated_channels(tmp_path)
    real_fstat = _model_standard_identities(monkeypatch)
    try:
        assert bf._channel_shapes(*fds) is None
        for standard in (0, 1, 2):
            def one_alias(fd, standard=standard):
                if fd == standard:
                    return real_fstat(fds[0])
                if fd in (0, 1, 2):
                    return SimpleNamespace(st_dev=-1, st_ino=0)
                return real_fstat(fd)
            monkeypatch.setattr(os, 'fstat', one_alias)
            with pytest.raises(bf.FormatRefusal, match='^PRIVATE_CHANNEL_REFUSED$'):
                bf._channel_shapes(*fds)
    finally:
        _close_generated_fds(fds)


@LINUX
@pytest.mark.parametrize('mode', [os.O_WRONLY, os.O_RDWR])
def test_input_readonly_rule_isolated_from_all_other_channel_checks(tmp_path, monkeypatch, mode):
    paths, fds = _generated_channels(tmp_path)
    _model_standard_identities(monkeypatch)
    wrong = os.open(paths[0], mode)
    try:
        assert bf._channel_shapes(*fds) is None
        with pytest.raises(bf.FormatRefusal, match='^PRIVATE_CHANNEL_REFUSED$'):
            bf._channel_shapes(wrong, fds[1], fds[2])
    finally:
        _close_generated_fds((*fds, wrong))


@LINUX
def test_regular_input_rule_isolated_by_positive_size_directory(tmp_path, monkeypatch):
    _, fds = _generated_channels(tmp_path)
    _model_standard_identities(monkeypatch)
    directory = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        assert 0 < os.fstat(directory).st_size <= bf.MAX_ADMIN_BYTES
        assert bf._channel_shapes(*fds) is None
        with pytest.raises(bf.FormatRefusal, match='^PRIVATE_CHANNEL_REFUSED$'):
            bf._channel_shapes(directory, fds[1], fds[2])
    finally:
        _close_generated_fds((*fds, directory))


@LINUX
def test_platform_refusal_keeps_its_code_through_descriptor_boundaries(tmp_path, monkeypatch):
    _, fds = _generated_channels(tmp_path)
    _model_standard_identities(monkeypatch)
    def unavailable(fd):
        raise bf.FormatRefusal('PLATFORM_REFUSED')
    monkeypatch.setattr(bf, '_fd_flags', unavailable)
    try:
        for call in (lambda: bf._result_shape(fds[2]), lambda: bf._channel_shapes(*fds)):
            with pytest.raises(bf.FormatRefusal, match='^PLATFORM_REFUSED$'):
                call()
    finally:
        _close_generated_fds(fds)


@pytest.mark.parametrize(('error', 'code'), [
    (MemoryError('GENERATED_CANARY'), 'RESOURCE_REFUSED'),
    (RuntimeError('GENERATED_CANARY'), 'INTERNAL_REFUSED'),
])
def test_scanner_exception_boundary_emits_only_closed_refusal(monkeypatch, error, code):
    def fail(self):
        raise error
    monkeypatch.setattr(bf._Scanner, 'run', fail)
    refused(b'{}', code)


@LINUX
def test_generated_adapter_hash_scan_same_buffer_two_pread_sequences_and_one_open(tmp_path, monkeypatch):
    raw = b'0'
    (tmp_path / 'leaf').write_bytes(raw)
    receipt = {'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}
    root = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    real_open, real_pread, real_hash, real_scan = os.open, os.pread, hashlib.sha256, bf.scan_syntax
    opened, reads, hashes, scanned = [], [], [], []
    def leaf_open(path, flags, **kwargs):
        assert path == 'leaf'
        opened.append(path)
        assert len(opened) == 1
        return real_open(path, flags, **kwargs)
    def pread(fd, count, offset):
        reads.append((fd, count, offset))
        return real_pread(fd, count, offset)
    def digest(buffer):
        hashes.append(buffer)
        return real_hash(buffer)
    def scan(buffer):
        scanned.append(buffer)
        return real_scan(buffer)
    def forbidden(*args, **kwargs):
        raise AssertionError('MMAP_SEEK_READ_OR_REOPEN_FORBIDDEN')
    monkeypatch.setattr(os, 'open', leaf_open)
    monkeypatch.setattr(os, 'pread', pread)
    monkeypatch.setattr(os, 'read', forbidden)
    monkeypatch.setattr(os, 'lseek', forbidden)
    monkeypatch.setattr(mmap, 'mmap', forbidden)
    monkeypatch.setattr(hashlib, 'sha256', digest)
    monkeypatch.setattr(bf, 'scan_syntax', scan)
    try:
        out = bf._observe_generated(root, ('leaf',), receipt)
        assert out['scan_outcome']['tag'] == 'COMPLETE'
        assert opened == ['leaf'] and len(scanned) == 1 and len(hashes) == 2
        assert hashes[0] is scanned[0]
        assert [x[2] for x in reads] == [0, 1, 0, 1]
        assert [x[1] for x in reads] == [2, 1, 2, 1]
        assert len({x[0] for x in reads}) == 1
    finally:
        os.close(root)


@LINUX
@pytest.mark.parametrize('fault', ['size', 'digest'])
def test_initial_authentication_failure_never_scans(tmp_path, monkeypatch, fault):
    (tmp_path / 'leaf').write_bytes(b'0')
    root = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    def forbidden(raw):
        raise AssertionError('SCAN_BEFORE_AUTHENTICATION')
    monkeypatch.setattr(bf, 'scan_syntax', forbidden)
    try:
        receipt = {'bytes': 2 if fault == 'size' else 1, 'sha256': 'a' * 64}
        code = 'SOURCE_CUSTODY_REFUSED' if fault == 'size' else 'SOURCE_DIGEST_REFUSED'
        with pytest.raises(bf.FormatRefusal, match='^' + code + '$'):
            bf._observe_generated(root, ('leaf',), receipt)
    finally:
        os.close(root)


@LINUX
def test_postcheck_drift_after_refused_scan_cannot_restore_statistics(tmp_path, monkeypatch):
    raw = b'{'
    leaf = tmp_path / 'leaf'
    leaf.write_bytes(raw)
    root = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    real_scan = bf.scan_syntax
    def drift(buffer):
        out = real_scan(buffer)
        assert out == {'tag': 'REFUSED', 'code': 'JSON_SYNTAX_REFUSED'}
        leaf.write_bytes(b'0')
        return out
    monkeypatch.setattr(bf, 'scan_syntax', drift)
    try:
        out = bf._observe_generated(root, ('leaf',), {'bytes': 1, 'sha256': hashlib.sha256(raw).hexdigest()})
        assert out['scan_outcome'] == {'tag': 'REFUSED', 'code': 'SOURCE_CUSTODY_REFUSED'}
    finally:
        os.close(root)


def test_numeric_token_conversion_is_forbidden_but_hex_escape_decode_is_allowed(monkeypatch):
    real_int = int
    def integer(value, base=10):
        assert base == 16
        return real_int(value, base)
    def floating(value):
        raise AssertionError('NUMERIC_VALUE_CONVERSION_FORBIDDEN')
    monkeypatch.setattr(bf, 'int', integer, raising=False)
    monkeypatch.setattr(bf, 'float', floating, raising=False)
    assert bf.scan_syntax(b'[123,1e999,"\\u0061"]')['tag'] == 'COMPLETE'


def test_limit_refusal_precedes_next_frame_or_node_bookkeeping(monkeypatch):
    scanner = bf._Scanner(b'[')
    class FullStack:
        def __len__(self):
            return bf.MAX_DEPTH
        def append(self, value):
            raise AssertionError('FRAME_ALLOCATED_BEFORE_DEPTH_REFUSAL')
    scanner.stack = FullStack()
    def node(kind):
        raise AssertionError('NODE_BEFORE_DEPTH_REFUSAL')
    monkeypatch.setattr(scanner, '_node', node)
    with pytest.raises(bf.FormatRefusal, match='^DEPTH_LIMIT_REFUSED$'):
        scanner._value()
    class UntouchableCounts:
        def __getitem__(self, key):
            raise AssertionError('COUNT_BEFORE_NODE_REFUSAL')
    scanner = bf._Scanner(b'0')
    scanner.nodes = bf.MAX_NODES
    scanner.counts = UntouchableCounts()
    with pytest.raises(bf.FormatRefusal, match='^NODE_LIMIT_REFUSED$'):
        scanner._node('number')
    assert scanner.nodes == bf.MAX_NODES


def test_key_buffer_never_extends_past_decoded_string_limit(monkeypatch):
    class BoundedKey(bytearray):
        def extend(self, raw):
            assert len(self) + len(raw) <= bf.MAX_STRING_BYTES
            return super().extend(raw)
    monkeypatch.setattr(bf, 'bytearray', BoundedKey, raising=False)
    refused(b'{"' + b'x' * (bf.MAX_STRING_BYTES + 1) + b'":0}', 'STRING_LIMIT_REFUSED')


def test_carrier_model_has_independent_exact_predicate_names():
    expected = {
        'in_container_private_capture', 'logging_disabled', 'worker_core_zero', 'carrier_core_zero',
        'isolated_bootstrap', 'no_writable_cwd', 'image_matches', 'all_loaded_origins_match',
        'preaccess_code_check', 'post_code_check', 'original_objects_excluded',
    }
    assert set(bf._CARRIER_PREDICATES) == expected and len(bf._CARRIER_PREDICATES) == len(expected)
    assert bf._generated_carrier_model(dict.fromkeys(expected, True))



def test_other_s01_stage_keeps_original_none_or_explicit_argv_provenance(monkeypatch):
    from cxr_audit import cli
    seen = []
    marker = object()
    def invocation(argv):
        seen.append(argv)
        return marker
    monkeypatch.setitem(sys.modules, 'cxr_audit.provenance.cohort_attempt',
                        SimpleNamespace(cli_invocation=invocation))
    captured = []
    def dispatch(stage, args):
        assert stage.id == 'S01'
        captured.append(args._invocation)
    monkeypatch.setattr(cli, '_dispatch', dispatch)
    monkeypatch.setattr(cli.sys, 'argv', ['program', 'S01'])
    assert cli.main() == 0
    explicit = ['S01']
    assert cli.main(explicit) == 0
    assert seen[0] is None and seen[1] is explicit
    assert captured == [marker, marker]



@LINUX
def test_generated_read_error_is_closed_and_never_reaches_scanner(tmp_path, monkeypatch):
    raw = b'0'
    (tmp_path / 'leaf').write_bytes(raw)
    receipt = {'bytes': 1, 'sha256': hashlib.sha256(raw).hexdigest()}
    root = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    def read_failure(*args):
        raise OSError('GENERATED_CANARY')
    def no_scan(raw):
        raise AssertionError('SCAN_AFTER_READ_FAILURE')
    monkeypatch.setattr(os, 'pread', read_failure)
    monkeypatch.setattr(bf, 'scan_syntax', no_scan)
    try:
        with pytest.raises(bf.FormatRefusal, match='^IO_REFUSED$') as err:
            bf._observe_generated(root, ('leaf',), receipt)
        assert str(err.value) == 'IO_REFUSED'
        assert err.value.args == ('IO_REFUSED',)  # context/tracebacks are not claimed erased
    finally:
        os.close(root)


@LINUX
def test_regular_leaf_replaced_between_stat_and_open_never_scans(tmp_path, monkeypatch):
    raw = b'0'
    leaf = tmp_path / 'leaf'
    leaf.write_bytes(raw)
    receipt = {'bytes': 1, 'sha256': hashlib.sha256(raw).hexdigest()}
    root = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    real_open = os.open
    def race(path, flags, **kwargs):
        if path == 'leaf':
            leaf.rename(tmp_path / 'retained_old_leaf')
            leaf.write_bytes(raw)
        return real_open(path, flags, **kwargs)
    def no_scan(raw):
        raise AssertionError('SCAN_AFTER_PREOPEN_IDENTITY_DRIFT')
    monkeypatch.setattr(os, 'open', race)
    monkeypatch.setattr(bf, 'scan_syntax', no_scan)
    try:
        with pytest.raises(bf.FormatRefusal, match='^SOURCE_CUSTODY_REFUSED$'):
            bf._observe_generated(root, ('leaf',), receipt)
    finally:
        os.close(root)


@LINUX
def test_second_digest_discriminates_when_other_metadata_is_modeled_equal(tmp_path, monkeypatch):
    raw = b'0'
    leaf = tmp_path / 'leaf'
    leaf.write_bytes(raw)
    receipt = {'bytes': 1, 'sha256': hashlib.sha256(raw).hexdigest()}
    root = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    real_scan = bf.scan_syntax
    def drift(buffer):
        result = real_scan(buffer)
        leaf.write_bytes(b'1')
        return result
    monkeypatch.setattr(bf, '_signature', lambda info: ('MODELED_EQUAL_METADATA',))
    monkeypatch.setattr(bf, 'scan_syntax', drift)
    try:
        result = bf._observe_generated(root, ('leaf',), receipt)
        assert result['scan_outcome'] == {'tag': 'REFUSED', 'code': 'SOURCE_CUSTODY_REFUSED'}
    finally:
        os.close(root)
