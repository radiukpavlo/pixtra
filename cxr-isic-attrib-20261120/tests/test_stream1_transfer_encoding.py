"""Synthetic S03 byte encodings; no real keys, images, gate or upload."""
import json

import pytest
import test_stream1_staging as staging_tests

from cxr_audit.cloud import staging
from cxr_audit.cloud.allowlist import CloudPolicyError

transport_fixture = staging_tests.transport_fixture
RATES = staging_tests.RATES
item = staging_tests.item


def inspect(fixture, root):
    canvas, _, path, transport = fixture
    return staging.build_dry_run([item(canvas), item(path, kind="manifest")],
                                 destination="modal", run_root=root, rates=RATES, transport=transport)


def test_canonical_csv_full_payload_round_trip_preserves_float64_boxes(transport_fixture, tmp_path):
    _, frame, path, _ = transport_fixture
    frame["boxes"] = [json.dumps([[10.25, 11.5, 20.125, 21.75]]), "[]"]
    raw = staging.canonical_transfer_csv(frame)
    path.write_bytes(raw)
    report = inspect(transport_fixture, tmp_path)
    assert report["transport_crosslinks"]["rows"] == 2
    assert report["transport_crosslinks"]["fold_binding_verified"] is False
    assert b"10.25,11.5,20.125,21.75" in raw
    assert path.read_bytes() == raw and report["uploads_performed"] == 0


@pytest.mark.parametrize("field,value", [
    ("shape", "[512.00000000000000000000000000000000000000000000000000000000000123,512]"),
    ("label_mask", "[1.00000000000000000000000000000000000000000000000000000000000123]"),
    ("boxes", "[[10.00000000000000000000000000000000000000000000000000000000000123,10,20,20]]"),
    ("shape", "[ 512, 512 ]"),
])
def test_csv_discarded_numeric_digits_and_json_whitespace_are_refused(transport_fixture, tmp_path, field, value):
    _, frame, path, _ = transport_fixture
    frame.loc[0, field] = value
    frame.to_csv(path, index=False)
    before = path.read_bytes()
    with pytest.raises(CloudPolicyError):
        inspect(transport_fixture, tmp_path)
    assert path.read_bytes() == before


@pytest.mark.parametrize("change", ["crlf", "bom", "column_order", "integer_spelling"])
def test_csv_requires_one_complete_byte_encoding(transport_fixture, tmp_path, change):
    _, frame, path, _ = transport_fixture
    raw = staging.canonical_transfer_csv(frame)
    if change == "crlf":
        raw = raw.replace(b"\n", b"\r\n")
    elif change == "bom":
        raw = b"\xef\xbb\xbf" + raw
    elif change == "column_order":
        frame = frame[list(reversed(frame.columns))]
        frame.to_csv(path, index=False)
        raw = path.read_bytes()
    else:
        raw = raw.replace(b",train,0,0,", b",train,00,0,", 1)
    path.write_bytes(raw)
    with pytest.raises(CloudPolicyError):
        inspect(transport_fixture, tmp_path)
    assert path.read_bytes() == raw


@pytest.mark.parametrize("field,value", [
    ("shape", "[512.0,512.0]"),
    ("shape", "[true,512]"),
    ("label_mask", "[1.0]"),
    ("label_mask", "[true]"),
])
def test_shape_and_label_mask_require_integer_values(transport_fixture, tmp_path, field, value):
    _, frame, path, _ = transport_fixture
    frame.loc[0, field] = value
    frame.to_csv(path, index=False)
    with pytest.raises(CloudPolicyError):
        inspect(transport_fixture, tmp_path)
