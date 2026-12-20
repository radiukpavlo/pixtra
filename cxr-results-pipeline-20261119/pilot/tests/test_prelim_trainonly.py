"""Synthetic checks of the train-only release extract (Codex review G2 H1): the streaming JSON scanner, the access
order (no sealed record is ever decoded; sealed master/projection rows never become full rows), equality with
load_release, and the fail-closed cases. No real or restricted data."""
import io
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

PILOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PILOT))
sys.path.insert(0, str(PILOT / "steps"))
import s14_trainonly_extract as S14
from cxr_pilot import release_trainonly as RT
from cxr_pilot.cohort import load_release

SEALED = "SEALED_PAYLOAD"
# StudyID is not the first key; strings hold braces, brackets and escaped quotes; the sealed T1 record nests objects
# with their own "StudyID" keys (only the top-level key counts); S1's key is written with a unicode escape.
RELEASE = r'''[
  {"ImageID": "I_V1", "findings": [{"sentence": "SEALED_PAYLOAD } ] {", "labels": ["x"], "boxes": [[0.1, 0.2, 0.3, 0.4]]}], "StudyID": "V1"},
  {"StudyID": "S2", "ImageID": "I_S2", "findings": []},
  {"meta": {"StudyID": "S1", "nested": [{"StudyID": "S3"}]}, "findings": [{"sentence": "SEALED_PAYLOAD \"q\" \\ b"}], "ImageID": "I_T1", "StudyID": "T1"},
  {"ImageID": "I_S1", "flag": true, "n": -1.5e3, "findings": [{"sentence": "brace } bracket ] quote \" esc \\\" {[", "labels": ["consolidation"], "abnormal": true, "boxes": [[0.1, 0.1, 0.5, 0.5]]}], "note": "café 😀", "StudyID": "S1"},
  {"StudyID":"T2","ImageID":"I_T2","findings":[{"sentence":"SEALED_PAYLOAD"}],"x":null},
  {"findings": [{"labels": ["infiltrates"], "abnormal": true}], "StudyID": "S3", "ImageID": "I_S3"}
]
'''
MASTER = pd.DataFrame([
    # StudyID, split, label_group, PatientID, PatientAge, PatientSex_DICOM, Year, note
    ("V1", "validation", "SEALED_PAYLOAD", "PV", "50", "F", "2015", "sealed, \"quoted\""),
    ("S1", "train", "consolidation", "P1", "70", "M", "2016", "a, b"),
    ("S1", "train", "Normal", "P1", "70", "M", "2016", ""),
    ("T1", "test", "SEALED_PAYLOAD", "PT", "40", "F", "2017", "x"),
    ("S2", "train", "Normal", "P2", "", "F", "2018", "NA"),
    ("T2", "test", "SEALED_PAYLOAD", "PT2", "41", "M", "2019", "y"),
    ("S3", "train", "infiltrates", "P1", "71", "M", "2017", "line"),
], columns=["StudyID", "split", "label_group", "PatientID", "PatientAge", "PatientSex_DICOM", "Year", "note"])
PROJECTION = pd.DataFrame([
    ("I_V1", "Manual review of DICOM fields", "PA"), ("I_S1", "Manual review of DICOM fields", "AP"),
    ("I_T1", "x", "PA"), ("I_T1", "x", "PA"), ("I_S2", "classifier", "PA"),
], columns=["ImageID", "MethodProjection", "Projection"])
SUMMARY = {"n_train_studies": 3, "n_train_patients": 2, "sealed_split_study_counts": {"test": 2, "validation": 1}}


@pytest.fixture
def src(tmp_path):
    d = tmp_path / "src"
    d.mkdir()
    MASTER.to_csv(d / "master.csv", index=False)
    PROJECTION.to_csv(d / "projection.csv", index=False)
    (d / "release.json").write_text(RELEASE, encoding="utf-8")
    (d / "summary.json").write_text(json.dumps(SUMMARY), encoding="utf-8")
    return d


def _cfg(master, release, projection):
    return {"paths": {"master_table": str(master), "release_json": str(release), "projection": str(projection)},
            "cohort": {"sample_id_prefix": "padchest_gr/"}}


@pytest.mark.parametrize("chunk", [1, 3, 17, 1 << 20])
def test_scanner_splits_records_and_keeps_train_only(chunk):
    gen = RT.scan_records(io.BytesIO(RELEASE.encode()), lambda s: s.startswith("S"), chunk)
    got = list(gen)
    assert [s for s, _ in got] == ["S2", "S1", "S3"]                      # source order, top-level StudyID only
    assert all(SEALED.encode() not in raw for _, raw in got)
    s1 = json.loads(got[1][1])
    assert s1["StudyID"] == "S1" and s1["note"] == "café \U0001F600"
    assert s1["findings"][0]["sentence"] == 'brace } bracket ] quote " esc \\" {['


def test_access_order_no_sealed_record_is_decoded(src, monkeypatch):
    loads_calls, load_calls, full_reads = [], [], []
    real_loads, real_load, real_read_csv = json.loads, json.load, pd.read_csv

    def rec_loads(s, *a, **k):
        loads_calls.append(s if isinstance(s, str) else bytes(s).decode("utf-8", "replace"))
        return real_loads(s, *a, **k)

    def rec_load(fh, *a, **k):
        load_calls.append(1)
        return real_load(fh, *a, **k)

    def rec_read_csv(*a, **k):
        df = real_read_csv(*a, **k)
        if k.get("usecols") is None and k.get("nrows") is None:         # a full-row read
            full_reads.append(df)
        return df

    monkeypatch.setattr(json, "loads", rec_loads)
    monkeypatch.setattr(json, "load", rec_load)
    monkeypatch.setattr(pd, "read_csv", rec_read_csv)
    ex = RT.extract_release(src / "master.csv", src / "release.json", src / "projection.csv", chunk=5)
    assert len(loads_calls) == 3 and not load_calls                       # exactly the three train records
    assert all(SEALED not in s for s in loads_calls)
    assert len(full_reads) == 2
    for df in full_reads:                                                 # no sealed row became a full row
        assert SEALED not in df.to_csv() and not df.isin(["I_V1", "I_T1", "I_T2", "V1", "T1", "T2"]).any().any()
    assert ex.split_study_counts == {"test": 2, "train": 3, "validation": 1}
    assert ex.counts["discarded_records"] == 3 and ex.counts["train_patients"] == 2


def test_extract_then_load_release_equals_load_release(src, tmp_path):
    out = tmp_path / "release_train"
    ex = RT.extract_release(src / "master.csv", src / "release.json", src / "projection.csv")
    RT.check_against_summary(ex.split_study_counts, ex.counts, SUMMARY)
    man = RT.write_extract(ex, out)
    assert RT.verify_extract(out, SUMMARY) == man
    orig = load_release(_cfg(src / "master.csv", src / "release.json", src / "projection.csv"))
    cfg = {"paths": RT.extract_paths(out), "cohort": {"sample_id_prefix": "padchest_gr/"}}
    RT.verify_config_paths(cfg["paths"], SUMMARY)
    new = load_release(cfg)
    pd.testing.assert_frame_equal(orig.cohort, new.cohort)
    assert orig.findings == new.findings and orig.label_groups == new.label_groups
    assert orig.sealed_counts == {k: v for k, v in man["split_study_counts"].items() if k != "train"}
    assert new.sealed_counts == {}
    assert SEALED not in (out / RT.RELEASE_OUT).read_text(encoding="utf-8")
    assert SEALED not in (out / RT.MASTER_OUT).read_text(encoding="utf-8")
    assert set(pd.read_csv(out / RT.PROJECTION_OUT)["ImageID"]) == {"I_S1", "I_S2"}
    with pytest.raises(RT.ExtractError) as e:
        RT.verify_config_paths(_cfg(src / "master.csv", src / "release.json", src / "projection.csv")["paths"])
    assert e.value.code == "CONFIG_NOT_EXTRACT"
    with pytest.raises(RT.ExtractError) as e:
        RT.write_extract(ex, out)
    assert e.value.code == "OUTPUT_EXISTS"


BAD_JSON = [
    (RELEASE[:-6], "JSON_MALFORMED"),
    ('{"StudyID": "A"}', "JSON_NOT_ARRAY"),
    ('﻿[{"StudyID": "A"}]', "JSON_NOT_ARRAY"),
    ("[1, 2]", "JSON_NOT_RECORDS"),
    ('[{"StudyID": "A"},]', "JSON_NOT_RECORDS"),
    ('[{"ImageID": "A", "x": {"StudyID": "B"}}]', "JSON_MISSING_STUDYID"),
    ('[{"StudyID": "A"}, {"StudyID": "A"}]', "JSON_DUPLICATE_STUDYID"),
    ('[{"StudyID": "A", "StudyID": "B"}]', "JSON_DUPLICATE_STUDYID"),
    ('[{"StudyID": 7}]', "JSON_STUDYID_NOT_STRING"),
    ('[{"StudyID": "A", "x": [1, 2}}]', "JSON_MALFORMED"),
    ('[{"StudyID": "A", "x": "\\q"}]', "JSON_MALFORMED"),
    ('[{"StudyID": "A", "x": "\\u12G4"}]', "JSON_MALFORMED"),
    ('[{"StudyID": "A", "x": "a\nb"}]', "JSON_MALFORMED"),
    ('[{"StudyID" "A"}]', "JSON_MALFORMED"),
    ('[{"StudyID": "A"}] x', "JSON_MALFORMED"),
    ("", "JSON_MALFORMED"),
]


@pytest.mark.parametrize("text,code", BAD_JSON)
def test_scanner_fails_closed(text, code):
    with pytest.raises(RT.ExtractError) as e:
        list(RT.scan_records(io.BytesIO(text.encode("utf-8")), lambda s: True, 4))
    assert e.value.code == code


def test_master_and_count_checks_fail_closed(src, tmp_path):
    two = pd.concat([MASTER, MASTER.iloc[[1]].assign(split="test")])
    two.to_csv(tmp_path / "two.csv", index=False)
    with pytest.raises(RT.ExtractError) as e:
        RT.read_master_trainonly(tmp_path / "two.csv")
    assert e.value.code == "MASTER_MULTI_SPLIT"
    MASTER.drop(columns=["Year"]).to_csv(tmp_path / "cols.csv", index=False)
    with pytest.raises(RT.ExtractError) as e:
        RT.read_master_trainonly(tmp_path / "cols.csv")
    assert e.value.code == "MASTER_COLUMNS"
    extra = pd.concat([MASTER, pd.DataFrame([("S4", "train", "Normal", "P4", "1", "F", "2020", "")],
                                            columns=MASTER.columns)])
    extra.to_csv(tmp_path / "extra.csv", index=False)
    with pytest.raises(RT.ExtractError) as e:
        RT.extract_release(tmp_path / "extra.csv", src / "release.json", src / "projection.csv")
    assert e.value.code == "TRAIN_RECORDS_MISSING"
    dup = pd.concat([PROJECTION, PROJECTION.iloc[[1]]])
    dup.to_csv(tmp_path / "dup.csv", index=False)
    with pytest.raises(RT.ExtractError) as e:
        RT.extract_release(src / "master.csv", src / "release.json", tmp_path / "dup.csv")
    assert e.value.code == "PROJECTION_DUPLICATE"
    ex = RT.extract_release(src / "master.csv", src / "release.json", src / "projection.csv")
    for bad in ({**SUMMARY, "n_train_studies": 4}, {**SUMMARY, "sealed_split_study_counts": {"test": 2}},
                {**SUMMARY, "n_train_patients": 3}):
        with pytest.raises(RT.ExtractError) as e:
            RT.check_against_summary(ex.split_study_counts, ex.counts, bad)
        assert e.value.code == "COUNT_MISMATCH"
    with pytest.raises(RT.ExtractError) as e:
        RT.check_against_summary(ex.split_study_counts, ex.counts, {"n_train_studies": 3})
    assert e.value.code == "SUMMARY_FIELD_MISSING"


# Codex re-check 100000Z "Specific checks": a quoted field spanning two physical lines. Records 0 (train) and 1
# (sealed) each span two lines, so physical line numbers and record positions differ from record 1 on.
MULTILINE_MASTER = (
    'StudyID,split,label_group,PatientID,PatientAge,PatientSex_DICOM,Year,note\n'
    'S1,train,consolidation,P1,70,M,2016,"first line\nsecond line"\n'
    'V1,validation,SEALED_PAYLOAD,PV,50,F,2015,"sealed\nmultiline, ""quoted"""\n'
    'S2,train,Normal,P2,,F,2018,plain\n'
    'T1,test,SEALED_PAYLOAD,PT,40,F,2017,x\n')
MULTILINE_PROJECTION = ('ImageID,MethodProjection,Projection\n'
                        'I_V1,"Manual review\nof DICOM fields",PA\n'
                        'I_S1,"Manual review\nof DICOM fields",AP\n'
                        'I_S2,classifier,PA\n')


def test_csv_quoted_field_spanning_two_lines_maps_record_positions(tmp_path):
    p = tmp_path / "multiline.csv"
    p.write_bytes(MULTILINE_MASTER.encode("utf-8"))
    calls = []
    pd.read_csv(p, dtype=str, keep_default_na=False, skiprows=lambda r: calls.append(r) or False)
    assert calls == [0, 1, 2, 3, 4]                       # header + 4 records: record positions, not physical lines
    for keep, ids in (([0], ["S1"]), ([1], ["V1"]), ([2], ["S2"]), ([3], ["T1"]), ([0, 2], ["S1", "S2"]),
                      ([1, 3], ["V1", "T1"]), ([0, 1, 2, 3], ["S1", "V1", "S2", "T1"])):
        got = RT._read_rows(p, keep, 4)
        assert got["StudyID"].tolist() == ids
        assert got.set_index("StudyID").loc[ids[0]].tolist() == next(
            r for r in pd.read_csv(p, dtype=str, keep_default_na=False).values.tolist() if r[0] == ids[0])[1:]
    mt, counts = RT.read_master_trainonly(p)
    assert mt["StudyID"].tolist() == ["S1", "S2"] and (mt["split"] == "train").all()
    assert mt["note"].tolist() == ["first line\nsecond line", "plain"]
    assert counts == {"test": 1, "train": 2, "validation": 1}
    q = tmp_path / "multiline_projection.csv"
    q.write_bytes(MULTILINE_PROJECTION.encode("utf-8"))
    proj = RT.read_projection_trainonly(q, {"I_S1", "I_S2"})
    assert proj.values.tolist() == [["I_S1", "Manual review\nof DICOM fields", "AP"], ["I_S2", "classifier", "PA"]]


def test_verify_detects_tampering_and_non_train_rows(src, tmp_path):
    out = tmp_path / "release_train"
    RT.write_extract(RT.extract_release(src / "master.csv", src / "release.json", src / "projection.csv"), out)
    p = out / RT.RELEASE_OUT
    p.write_bytes(p.read_bytes().replace(b"S2", b"S9"))
    with pytest.raises(RT.ExtractError) as e:
        RT.verify_extract(out)
    assert e.value.code == "MANIFEST_DIGEST"
    p.write_bytes(p.read_bytes().replace(b"S9", b"S2"))
    RT.verify_extract(out)
    # a forged extract whose manifest matches but whose master table holds a sealed row
    mt = pd.read_csv(out / RT.MASTER_OUT, dtype=str, keep_default_na=False)
    pd.concat([mt, MASTER.iloc[[0]]]).to_csv(out / RT.MASTER_OUT, index=False)
    man = json.loads((out / RT.MANIFEST).read_text(encoding="utf-8"))
    sha, size = RT._sha_bytes(out / RT.MASTER_OUT)
    man["files"][RT.MASTER_OUT] = {"sha256": sha, "bytes": size}
    (out / RT.MANIFEST).write_text(json.dumps(man), encoding="utf-8")
    with pytest.raises(RT.ExtractError) as e:
        RT.verify_extract(out)
    assert e.value.code == "EXTRACT_NOT_TRAIN"


def test_s14_writes_verifies_and_reports_codes_only(src, tmp_path, monkeypatch, capsys):
    out = tmp_path / "release_train"
    base = ["s14", "--master-table", str(src / "master.csv"), "--release-json", str(src / "release.json"),
            "--projection", str(src / "projection.csv"), "--cohort-summary", str(src / "summary.json")]
    monkeypatch.setattr(sys, "argv", base + ["--out", str(out)])
    assert S14.main() == 0
    monkeypatch.setattr(sys, "argv", ["s14", "--verify", str(out), "--cohort-summary", str(src / "summary.json")])
    assert S14.main() == 0
    capsys.readouterr()
    (src / "summary.json").write_text(json.dumps({**SUMMARY, "n_train_studies": 5}), encoding="utf-8")
    out2 = tmp_path / "release_train_2"
    monkeypatch.setattr(sys, "argv", base + ["--out", str(out2)])
    assert S14.main() == 2
    err = capsys.readouterr().err
    assert err.strip() == "ERROR COUNT_MISMATCH ExtractError"            # code and class only
    assert not out2.exists() and not (tmp_path / "release_train_2.partial").exists()
    monkeypatch.setattr(sys, "argv", base[:2] + [str(tmp_path / "absent.csv")] + base[3:] + ["--out", str(out2)])
    assert S14.main() == 2
    err = capsys.readouterr().err
    assert str(tmp_path) not in err and "absent" not in err
