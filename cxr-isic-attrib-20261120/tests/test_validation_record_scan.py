"""Synthetic tests of the src record splitter and the minimal-field decoder (G3 design R5 2.1, 2.6). No real data."""
from __future__ import annotations

import io
import json

import pytest

from cxr_audit.data import validation_record_scan as scan

# StudyID is not always the first key; strings hold braces, brackets and escaped quotes; a record nests objects with
# their own "StudyID" keys (only the top-level key counts); one key is written with a unicode escape.
RELEASE = r'''[
  {"ImageID": "I_V1", "findings": [{"sentence": "SENTINEL } ] {", "labels": ["x"], "boxes": [[0.1, 0.2, 0.3, 0.4]]}], "StudyID": "V1"},
  {"StudyID": "S2", "ImageID": "I_S2", "findings": []},
  {"meta": {"StudyID": "S1", "nested": [{"StudyID": "S3"}]}, "findings": [{"sentence": "SENTINEL \"q\" \\ b"}], "ImageID": "I_T1", "StudyID": "T1"},
  {"ImageID": "I_S1", "flag": true, "n": -1.5e3, "findings": [{"sentence_en": "brace } bracket ] quote \" esc \\\" {[", "labels": ["consolidation"], "abnormal": true}], "note": "caf\u00e9", "Stud\u0079ID": "S1"},
  {"StudyID":"T2","ImageID":"I_T2","findings":[{"sentence":"SENTINEL"}],"x":null}
]
'''


def split(data: bytes, keep, chunk=scan.CHUNK):
    return list(scan.scan_records(io.BytesIO(data), keep, chunk))


@pytest.mark.parametrize("chunk", [1, 2, 3, 7, 64, scan.CHUNK])
def test_splitter_keeps_only_requested_records_at_any_chunk_size(chunk):
    data = RELEASE.encode("utf-8")
    got = split(data, lambda s: s in {"S1", "S2"}, chunk)
    assert [sid for sid, _ in got] == ["S2", "S1"]
    for sid, raw in got:
        obj = json.loads(raw)                       # the test may decode; the module never does
        assert obj["StudyID"] == sid


@pytest.mark.parametrize(("data", "kind"), [
    (b'{"StudyID": "a"}', "not_array"),
    (b'[1]', "element_not_object"),
    (b'[{"ImageID": "x"}]', "missing_studyid"),
    (b'[{"StudyID": 5}]', "studyid_not_string"),
    (b'[{"StudyID": "a"}, {"StudyID": "a"}]', "duplicate_studyid"),
    (b'[{"StudyID": "a", "StudyID": "b"}]', "duplicate_studyid_key"),
    (b'[{"StudyID": "a"}', "truncated"),
    (b'[{"StudyID": "a"}] x', "content_after_array"),
    (b'[{"StudyID": "a\x01"}]', "malformed"),
    (b'[{"StudyID": "a", "x": [}]', "malformed"),
])
def test_splitter_fails_closed(data, kind):
    with pytest.raises(scan.RecordScanError) as exc:
        split(data, lambda s: True)
    assert exc.value.kind == kind and str(exc.value) == kind


def test_splitter_never_decodes_unkept_values(monkeypatch):
    decoded = []
    real = scan._decode_string
    monkeypatch.setattr(scan, "_decode_string", lambda raw: decoded.append(real(raw)) or decoded[-1])
    split(RELEASE.encode("utf-8"), lambda s: s == "S2")
    assert not any("SENTINEL" in s for s in decoded)
    assert {"V1", "S2", "T1", "S1", "T2"} <= set(decoded)


# ----------------------------------------------------------------------------------------------- minimal decoder
def reducer_log():
    calls = []

    def reduce(labels):
        calls.append(labels)
        return frozenset(t for t in labels if t in {"consolidation", "infiltrates", "alveolar pattern"})

    return reduce, calls


def test_minimal_decoder_any_key_order_and_negatives_without_labels():
    raw = (b'{"findings": [{"abnormal": false, "sentence_en": "SENTINEL_NEG"},'
           b' {"labels": ["consolidation", "SENTINEL_LABEL"], "boxes": [[0, 0, 1, 1]], "abnormal": true,'
           b' "sentence_en": "SENTINEL_POS", "locations": ["SENTINEL_LOC"]},'
           b' {"sentence_en": "x", "abnormal": false, "labels": ["SENTINEL_NEG_LABEL"]}],'
           b' "PreviousStudyID": "SENTINEL_PREV", "ImageID": "I\\u0031.png", "StudyID": "S1"}')
    reduce, calls = reducer_log()
    rec = scan.decode_minimal(raw, reduce)
    assert rec.study_id == "S1" and rec.image_id == "I1.png"
    assert rec.findings == (scan.MinimalFinding(False, frozenset()), scan.MinimalFinding(True, frozenset({"consolidation"})),
                            scan.MinimalFinding(False, frozenset()))
    assert calls == [("consolidation", "SENTINEL_LABEL")]    # labels of abnormal findings only


def test_minimal_decoder_materialises_no_other_value(monkeypatch):
    decoded = []
    real = scan._decode_string
    monkeypatch.setattr(scan, "_decode_string", lambda raw: decoded.append(real(raw)) or decoded[-1])
    raw = (b'{"StudyID": "S1", "ImageID": "I1.png", "sentence_es": "SENTINEL_A", "findings": [{"sentence_en": "SENTINEL_B",'
           b' "abnormal": false, "labels": ["SENTINEL_C"], "boxes": [{"k": "SENTINEL_D"}]}, {"sentence_en": "SENTINEL_E",'
           b' "abnormal": true, "labels": ["infiltrates"], "locations": ["SENTINEL_F"], "progression": "SENTINEL_G"}]}')
    scan.decode_minimal(raw, reducer_log()[0])
    values = [s for s in decoded if s not in {"StudyID", "ImageID", "findings", "sentence_es", "sentence_en", "abnormal",
                                               "labels", "boxes", "locations", "progression"}]
    assert values == ["S1", "I1.png", "infiltrates"]


@pytest.mark.parametrize(("raw", "kind"), [
    (b'{"StudyID": "S1", "ImageID": "I"}', "findings_missing"),
    (b'{"StudyID": "S1", "ImageID": "I", "findings": {}}', "findings_missing"),
    (b'{"StudyID": "S1", "ImageID": "I", "findings": [1]}', "finding_not_object"),
    (b'{"StudyID": "S1", "ImageID": "I", "findings": [{"sentence_en": "s", "abnormal": "yes"}]}', "abnormal_not_boolean"),
    (b'{"StudyID": "S1", "ImageID": "I", "findings": [{"sentence_en": "s", "abnormal": null}]}', "abnormal_not_boolean"),
    (b'{"StudyID": "S1", "ImageID": "I", "findings": [{"sentence_en": "s"}]}', "abnormal_not_boolean"),
    (b'{"StudyID": "S1", "ImageID": "I", "findings": [{"abnormal": false}]}', "sentence_missing"),
    (b'{"StudyID": "S1", "ImageID": "I", "findings": [{"sentence_en": "", "abnormal": false}]}', "sentence_missing"),
    (b'{"StudyID": "S1", "ImageID": "I", "findings": [{"sentence_en": 3, "abnormal": false}]}', "sentence_missing"),
    (b'{"StudyID": "S1", "ImageID": "I", "findings": [{"sentence_en": "s", "abnormal": true}]}', "labels_invalid"),
    (b'{"StudyID": "S1", "ImageID": "I", "findings": [{"sentence_en": "s", "abnormal": true, "labels": [""]}]}', "labels_invalid"),
    (b'{"StudyID": "S1", "ImageID": "I", "findings": [{"sentence_en": "s", "abnormal": true, "labels": [3]}]}', "labels_invalid"),
    (b'{"StudyID": "S1", "ImageID": "I", "findings": [{"sentence_en": "s", "abnormal": true, "abnormal": false}]}', "duplicate_key"),
    (b'{"StudyID": "S1", "ImageID": 5, "findings": []}', "identifier_not_string"),
    (b'{"StudyID": "S1", "findings": []}', "identifier_missing"),
    (b'[]', "record_not_object"),
    (b'{"StudyID": "S1", "ImageID": "I", "findings": []} x', "malformed"),
    (b'{"StudyID": "S1", "ImageID": "I", "findings": [], "x": tru}', "malformed"),
    (b'{"StudyID": "S1", "ImageID": "I", "findings": [], "x": "a\\q"}', "malformed"),
])
def test_minimal_decoder_refusals(raw, kind):
    with pytest.raises(scan.RecordDecodeError) as exc:
        scan.decode_minimal(raw, reducer_log()[0])
    assert exc.value.kind == kind and str(exc.value) == kind


def test_minimal_decoder_depth_limit():
    raw = b'{"StudyID": "S1", "ImageID": "I", "findings": [], "x": ' + b"[" * 100 + b"]" * 100 + b"}"
    with pytest.raises(scan.RecordDecodeError) as exc:
        scan.decode_minimal(raw, reducer_log()[0])
    assert exc.value.kind == "too_deep"


def test_whitelist_hook_is_a_refusing_stub():
    with pytest.raises(scan.WhitelistComparisonNotAuthorized):
        scan.decode_minimal(b'{"StudyID": "S1", "ImageID": "I", "findings": []}', reducer_log()[0],
                            whitelist=[{"sentence_en": "no consolidation.", "labels": ["consolidation"]}])
