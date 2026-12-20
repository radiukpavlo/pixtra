"""Synthetic checks of the C4 allocation child (G3 design R5 2.1, 2.6): the src splitter port against the pilot
scanner, the child boundary (one JSON line or one fixed code, empty stdout, no file), and in-process equality with
the src kernel. No real or restricted data; the child runs on files in a temporary folder."""
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

PILOT = Path(__file__).resolve().parents[1]
REPO = PILOT.parent
sys.path.insert(0, str(PILOT))
sys.path.insert(0, str(REPO / "src"))
from cxr_pilot import prelim_valalloc as PV
from cxr_pilot import release_trainonly as RT

from cxr_audit.data import validation_allocation as va
from cxr_audit.data import validation_record_scan as scan
from cxr_audit.semantics.registry import load_registry

RELEASE = r'''[
  {"ImageID": "I_V1", "findings": [{"sentence": "SEALED } ] {", "labels": ["x"], "boxes": [[0.1, 0.2, 0.3, 0.4]]}], "StudyID": "V1"},
  {"StudyID": "S2", "ImageID": "I_S2", "findings": []},
  {"meta": {"StudyID": "S1", "nested": [{"StudyID": "S3"}]}, "findings": [{"sentence": "SEALED \"q\" \\ b"}], "ImageID": "I_T1", "StudyID": "T1"},
  {"ImageID": "I_S1", "flag": true, "n": -1.5e3, "findings": [{"sentence": "brace } bracket ] quote \" esc \\\" {[", "labels": ["consolidation"], "abnormal": true}], "note": "caf\u00e9", "Stud\u0079ID": "S1"},
  {"StudyID":"T2","ImageID":"I_T2","findings":[{"sentence":"SEALED"}],"x":null},
  {"findings": [{"labels": ["infiltrates"], "abnormal": true}], "StudyID": "S3", "ImageID": "I_S3"}
]
'''


@pytest.mark.parametrize("chunk", [1, 3, 5, 16, 1 << 20])
@pytest.mark.parametrize("keep", [{"S1", "S2", "S3"}, {"V1", "T2"}, set()])
def test_src_splitter_port_equals_pilot_scanner(chunk, keep):
    data = RELEASE.encode("utf-8")
    ours = list(scan.scan_records(io.BytesIO(data), lambda s: s in keep, chunk))
    theirs = list(RT.scan_records(io.BytesIO(data), lambda s: s in keep, chunk))
    assert ours == theirs


@pytest.mark.parametrize("data", [b'{"StudyID": "a"}', b'[1]', b'[{"ImageID": "x"}]', b'[{"StudyID": 5}]',
                                  b'[{"StudyID": "a"}, {"StudyID": "a"}]', b'[{"StudyID": "a"}', b'[{"StudyID": "a"}] x',
                                  b'[{"StudyID": "a", "x": [}]'])
def test_src_splitter_port_fails_where_pilot_fails(data):
    with pytest.raises(RT.ExtractError):
        list(RT.scan_records(io.BytesIO(data), lambda s: True))
    with pytest.raises(scan.RecordScanError):
        list(scan.scan_records(io.BytesIO(data), lambda s: True))


# ----------------------------------------------------------------------------------------------- synthetic release
MASTER_COLS = ["StudyID", "ImageID", "label", "split", "PatientID", "label_group", "sentence_en"]


def png(path: Path, w=8, h=6, mode="I;16", fill="ramp"):
    arr = np.arange(w * h, dtype=np.int64).reshape(h, w) * 37 + 11 if fill == "ramp" else np.full((h, w), 9)
    img = Image.fromarray(arr.astype(np.uint16)) if mode == "I;16" else Image.fromarray((arr % 256).astype(np.uint8))
    img.save(path, "PNG")


def write_release(root: Path, *, extra_master=(), records=None, images=None):
    rows = [["T1", "T1.png", "x", "train", "PT1", "pleural effusion", "SEALED_TRAIN_TEXT"],
            ["X1", "X1.png", "x", "test", "SENTINEL_TEST_PATIENT", "SENTINEL_TEST_GROUP", "SEALED_TEST_TEXT"],
            ["S1", "S1.png", "x", "validation", "P1", "consolidation", "SEALED_VAL_TEXT"],
            ["S2", "S2.png", "x", "validation", "P2", "Normal", "SEALED_VAL_TEXT"],
            ["S3", "S3.png", "x", "validation", "P3", "cardiomegaly", "SEALED_VAL_TEXT"],
            ["S4", "S4.png", "x", "validation", "P3", "cardiomegaly", "SEALED_VAL_TEXT"], *extra_master]
    pd.DataFrame(rows, columns=MASTER_COLS).to_csv(root / "master_table.csv", index=False, lineterminator="\n")
    pos = {"sentence_en": "SEALED_POS", "abnormal": True, "labels": ["consolidation"], "boxes": [], "locations": []}
    neg = {"sentence_en": "SEALED_NEG", "abnormal": False}
    if records is None:
        records = [{"StudyID": "T1", "ImageID": "T1.png", "findings": [pos]},
                   {"StudyID": "X1", "ImageID": "X1.png", "findings": [{"sentence_en": "SEALED", "abnormal": "?"}]},
                   {"StudyID": "S1", "ImageID": "S1.png", "findings": [pos, neg]},
                   {"StudyID": "S2", "ImageID": "S2.png", "findings": []},
                   {"StudyID": "S3", "ImageID": "S3.png", "findings": [neg]},
                   {"StudyID": "S4", "ImageID": "S4.png", "findings": []}]
    (root / "release.json").write_bytes(json.dumps(records).encode("utf-8"))
    imgs = root / "images"
    imgs.mkdir(exist_ok=True)
    for name in images if images is not None else ("S1.png", "S2.png", "S3.png", "S4.png"):
        png(imgs / name)


def config(root: Path, **over):
    _blobs, ksha = PV.kernel_identity(REPO)
    cfg = {"repo": str(REPO), "master_table": str(root / "master_table.csv"), "release_json": str(root / "release.json"),
           "images": str(root / "images"), "policy": va.DEFAULT_POLICY.to_dict(), "n_validation_public": 4,
           "kernel_sha256": ksha, "binding_sha256": PV.file_sha256(REPO / PV.BINDING_REL),
           "registry_sha256": PV.file_sha256(REPO / PV.REGISTRY_REL), "train_cohort": None}
    cfg.update(over)
    return cfg


def tree(root: Path):
    return sorted((str(p.relative_to(root)), p.stat().st_size) for p in root.rglob("*"))


def test_child_success_one_line_and_equal_to_in_process(tmp_path):
    write_release(tmp_path)
    before = tree(tmp_path)
    code, out = PV.run_allocation(config(tmp_path))
    assert code == 0 and set(out) == set(PV.OUTPUT_KEYS)
    assert tree(tmp_path) == before                                   # the child wrote no file
    readers = PV.ValidationReaders(tmp_path / "master_table.csv", tmp_path / "release.json", tmp_path / "images")
    cfg = config(tmp_path)
    ctx = va.AllocationContext(binding=json.loads((REPO / PV.BINDING_REL).read_text(encoding="utf-8")),
                               binding_sha256=cfg["binding_sha256"], registry=load_registry(),
                               registry_sha256=cfg["registry_sha256"], kernel_sha256=cfg["kernel_sha256"],
                               n_validation_public=4)
    internal = va._allocate_core(readers, va.DEFAULT_POLICY, ctx)
    assert internal["strata"] == {"padchest_gr/P1": "positive", "padchest_gr/P2": "negative", "padchest_gr/P3": "negative"}
    rows = out.pop("select_rows")
    assert out == {"select": list(internal["select"]), "allocation_digest": internal["allocation_digest"],
                   "select_digest": internal["select_digest"], "image_receipts_sha256": internal["image_receipts_sha256"]}
    master = pd.read_csv(tmp_path / "master_table.csv", dtype=str)
    expect = [i for i, p in enumerate(master["PatientID"]) if "padchest_gr/" + p in set(internal["select"])
              and master["split"][i] == "validation"]
    assert rows == expect


def test_child_reads_the_train_reference(tmp_path):
    write_release(tmp_path)
    pd.DataFrame({"patient_id": ["padchest_gr/PT1", "padchest_gr/P2"]}).to_parquet(tmp_path / "ref.parquet")
    assert PV.run_allocation(config(tmp_path, train_cohort=str(tmp_path / "ref.parquet"))) == (12, None)


@pytest.mark.parametrize(("change", "code"), [
    ("missing_image", 16), ("kernel_sha", 10), ("policy", 10), ("count", 11), ("normal_mix", 13),
    ("truncated_json", 14), ("bad_abnormal", 15), ("overlap", 12), ("missing_record", 13), ("rgb", 20),
])
def test_child_failures_give_only_the_code(tmp_path, change, code):
    over = {}
    if change == "missing_image":
        write_release(tmp_path, images=("S1.png", "S2.png", "S3.png"))
    elif change == "normal_mix":
        write_release(tmp_path, extra_master=[["S2", "S2.png", "x", "validation", "P2", "pneumonia", "t"]])
    elif change == "overlap":
        write_release(tmp_path, extra_master=[["T9", "T9.png", "x", "train", "P3", "x", "t"]],
                      records=None)
        recs = json.loads((tmp_path / "release.json").read_text(encoding="utf-8"))
        recs.append({"StudyID": "T9", "ImageID": "T9.png", "findings": []})
        (tmp_path / "release.json").write_text(json.dumps(recs), encoding="utf-8")
    else:
        write_release(tmp_path)
    if change == "kernel_sha":
        over["kernel_sha256"] = "0" * 64
    elif change == "policy":
        over["policy"] = {**va.DEFAULT_POLICY.to_dict(), "frame_source": "skipped/1"}
    elif change == "count":
        over["n_validation_public"] = 455
    elif change == "truncated_json":
        data = (tmp_path / "release.json").read_bytes()
        (tmp_path / "release.json").write_bytes(data[:-5])
    elif change == "bad_abnormal":
        recs = json.loads((tmp_path / "release.json").read_text(encoding="utf-8"))
        recs[3]["findings"] = [{"sentence_en": "SEALED", "abnormal": 1}]
        (tmp_path / "release.json").write_text(json.dumps(recs), encoding="utf-8")
    elif change == "missing_record":
        recs = json.loads((tmp_path / "release.json").read_text(encoding="utf-8"))
        (tmp_path / "release.json").write_text(json.dumps(recs[:-1]), encoding="utf-8")
    elif change == "rgb":
        Image.fromarray(np.zeros((6, 8, 3), dtype=np.uint8), mode="RGB").save(tmp_path / "images" / "S4.png", "PNG")
    before = tree(tmp_path)
    assert PV.run_allocation(config(tmp_path, **over)) == (code, None)
    assert tree(tmp_path) == before


def test_child_refuses_bad_config_and_extra_argv():
    assert PV.child_main([]) == 10
    assert PV.child_main(["not json"]) == 10
    assert PV.child_main([json.dumps({"repo": str(REPO)})]) == 10


def test_master_pass2_never_returns_other_split_rows(tmp_path):
    write_release(tmp_path)
    readers = PV.ValidationReaders(tmp_path / "master_table.csv", tmp_path / "release.json", tmp_path / "images")
    rows = readers.master_rows(va.MASTER_PASS2, ("train", "validation"))
    assert all(r[3] in ("train", "validation") for r in rows)
    assert not any("SENTINEL" in v for r in rows for v in r)
    assert readers.master_rows(va.MASTER_PASS1, None)[1] == ("X1", "test")


def test_parent_rejects_protocol_violations(monkeypatch, tmp_path):
    write_release(tmp_path)
    cfg = config(tmp_path)

    class P:
        def __init__(self, rc, out):
            self.returncode, self.stdout = rc, out

    good = {"select": ["padchest_gr/P1"], "allocation_digest": "a" * 64, "select_digest": "b" * 64,
            "image_receipts_sha256": "c" * 64, "select_rows": [2]}
    bad_outputs = [(0, (json.dumps({**good, "select_rows": []}) + "\n").encode()),
                   (0, (json.dumps({**good, "select_rows": [3, 2]}) + "\n").encode()),
                   (0, (json.dumps({**good, "select_rows": [-1]}) + "\n").encode()),
                   (0, (json.dumps({k: v for k, v in good.items() if k != "select_rows"}) + "\n").encode()),
                   (0, b""), (0, b"x\n"), (0, (json.dumps(good) + "\n" + json.dumps(good) + "\n").encode()),
                   (0, (json.dumps({**good, "strata": {}}) + "\n").encode()),
                   (0, (json.dumps({**good, "select": ["P1"]}) + "\n").encode()),
                   (0, (json.dumps({**good, "select": []}) + "\n").encode()),
                   (0, (json.dumps({**good, "image_receipts_sha256": "none"}) + "\n").encode()),
                   (13, b"something")]
    for rc, stdout in bad_outputs:
        monkeypatch.setattr(PV.subprocess, "run", lambda *a, _r=rc, _s=stdout, **k: P(_r, _s))
        with pytest.raises(PV.ValAllocError):
            PV.run_allocation(cfg)
    monkeypatch.setattr(PV.subprocess, "run", lambda *a, **k: P(0, (json.dumps(good) + "\n").encode()))
    assert PV.run_allocation(cfg) == (0, good)


def test_child_argv_is_isolated_and_quiet():
    argv = PV.child_argv({"repo": "/workspace"}, python="python")
    assert argv[:4] == ["python", "-I", "-B", "-c"] and "child_main" in argv[4]
    assert hashlib.sha256(argv[4].encode()).hexdigest() == hashlib.sha256(PV.BOOT.encode()).hexdigest()
