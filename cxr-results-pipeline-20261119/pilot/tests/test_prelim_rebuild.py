"""Synthetic, torch-free checks of C0's rebuild from source (PI FINAL 20261118-1137 item 1): the CheXmask train-only
reader, the pre-decode gate (no PNG opened after a failed check), equality of the rebuilt cohort, table B and canvases
with the pilot 01 recipe (s01/s02 main on the unfiltered sources), the receipt inputs, rerun and inconsistent states.
No real or restricted data."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

PIL = pytest.importorskip("PIL")
from PIL import Image

PILOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PILOT))
sys.path.insert(0, str(PILOT / "steps"))
from cxr_pilot import chexmask, imaging
from cxr_pilot import prelim_rebuild as PR
from cxr_pilot import release_trainonly as RT
from cxr_pilot.common import hash_ids, load_config

SEALED = "SEALED_PAYLOAD"
H, W = 24, 20
# (StudyID, ImageID, PatientID, split, label_groups, findings)
STUDIES = [
    ("S1", "img_s1.png", "P1", "train", ["consolidation"],
     [{"sentence_en": "Left lower consolidation.", "abnormal": True, "labels": ["consolidation"],
       "locations": ["left", "lower lung field"], "boxes": [[0.1, 0.5, 0.4, 0.9]]}]),
    ("S2", "img_s2.png", "P1", "train", ["Normal"],
     [{"sentence_en": "No pleural effusion.", "abnormal": False, "labels": [], "locations": [], "boxes": []}]),
    ("S3", "img_s3.png", "P2", "train", ["infiltrates", "cardiomegaly"],
     [{"sentence_en": "Bilateral infiltrates.", "abnormal": True, "labels": ["infiltrates"],
       "locations": ["bilateral"], "boxes": []},
      {"sentence_en": "Cardiomegaly.", "abnormal": True, "labels": ["cardiomegaly"], "locations": [], "boxes": []}]),
    ("S4", "img_s4.png", "P3", "train", ["cardiomegaly"],
     [{"sentence_en": "Cardiomegaly.", "abnormal": True, "labels": ["cardiomegaly"], "locations": [], "boxes": []}]),
    ("S5", "img_s5.png", "P4", "train", ["Normal"], []),
    ("S6", "img_s6.png", "P5", "train", ["alveolar pattern"],
     [{"sentence_en": "Right alveolar pattern.", "abnormal": True, "labels": ["alveolar pattern"],
       "locations": ["right"], "boxes": [[0.6, 0.2, 0.9, 0.6]]}]),
    ("S7", "img_s7.png", "P6", "train", ["Normal"], []),
    ("V1", "img_v1.png", "PV", "validation", [SEALED], [{"sentence_en": SEALED, "abnormal": True, "labels": ["x"]}]),
    ("T1", "img_t1.png", "PT", "test", [SEALED], [{"sentence_en": SEALED, "abnormal": True, "labels": ["y"]}]),
]
TRAIN_IMAGES = {s[1] for s in STUDIES if s[3] == "train"}
SEALED_IMAGES = {s[1] for s in STUDIES if s[3] != "train"}


def _rle(h, w, start, length):
    return f"{start} {length}"


def make_sources(root: Path, rename: dict | None = None) -> dict:
    """Synthetic release, projection, CheXmask CSV and 16-bit PNGs (train and sealed) under root/src."""
    rename = rename or {}
    src = root / "src"
    imgs = src / "images"
    imgs.mkdir(parents=True)
    rng = np.random.default_rng(7)
    master, records, proj, cm = [], [], [], []
    for k, (sid, img, pid, split, groups, findings) in enumerate(STUDIES):
        img_id = rename.get(img, img)
        Image.fromarray(rng.integers(100, 60000, size=(H, W)).astype(np.uint16)).save(imgs / img)
        for g in groups:
            master.append((sid, split, g, pid, str(40 + k), "M" if k % 2 else "F", "2016"))
        records.append({"ImageID": img_id, "findings": findings, "StudyID": sid})
        proj.append((img_id, "Manual review of DICOM fields", "PA" if k % 2 else "AP"))
        h, w = (H, W) if k != 3 else (H + 1, W)         # one dimension mismatch; S5 has no CheXmask row
        if sid != "S5":
            cm.append((img_id, "0.91" if k != 5 else "0.5", _rle(h, w, 30, 40), _rle(h, w, 50, 60),
                       _rle(h, w, 200, 30), str(h), str(w), SEALED if split != "train" else "lm"))
    pd.DataFrame(master, columns=["StudyID", "split", "label_group", "PatientID", "PatientAge",
                                  "PatientSex_DICOM", "Year"]).to_csv(src / "master.csv", index=False)
    (src / "release.json").write_text(json.dumps(records), encoding="utf-8")
    pd.DataFrame(proj, columns=["ImageID", "MethodProjection", "Projection"]).to_csv(src / "projection.csv",
                                                                                     index=False)
    pd.DataFrame(cm, columns=[*chexmask.COLS, "Landmarks"]).to_csv(src / "chexmask.csv", index=False)
    return {"release_json": str(src / "release.json"), "master_table": str(src / "master.csv"),
            "projection": str(src / "projection.csv"), "chexmask_csv": str(src / "chexmask.csv"),
            "images": str(imgs), "registry": str(PILOT / "configs" / "registry_pilot01.yaml")}


def _write_cfg(path: Path, cfg: dict) -> dict:
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return load_config(path)


def _recipe(cfg: dict) -> dict:
    cfg["cohort"]["aux_min_positive_train_studies"] = 1      # tiny synthetic cohort; same value on both sides
    return cfg


@pytest.fixture(scope="module")
def pilot_ref(tmp_path_factory):
    """The pilot 01 recipe as executed: s01 and s02 main on the unfiltered synthetic sources."""
    root = tmp_path_factory.mktemp("pilotref")
    paths = make_sources(root)
    base = _recipe(yaml.safe_load((PILOT / "configs" / "pilot01.yaml").read_text(encoding="utf-8")))
    base["paths"].update(paths, cache=str(root / "cache"), artifacts=str(root / "art"), results=str(root / "res"))
    cfg_path = root / "pilot01.yaml"
    pcfg = _write_cfg(cfg_path, base)
    import s01_build_cohort
    import s02_build_cache
    argv = sys.argv
    try:
        sys.argv = ["s01", str(cfg_path)]
        s01_build_cohort.main()
        sys.argv = ["s02", str(cfg_path)]
        s02_build_cache.main()
    finally:
        sys.argv = argv
    raw = (root / "res" / "cohort_summary.json").read_bytes()
    return {"root": root, "paths": paths, "pcfg": pcfg, "tracked": json.loads(raw),
            "tracked_sha": hashlib.sha256(raw).hexdigest()}


class _Log:
    def __init__(self):
        self.lines = []

    def info(self, msg, *a):
        self.lines.append(msg % a if a else msg)

    warning = info


def c0_cfg(ref: dict, root: Path, paths: dict, n_rows: int, ordered: str) -> dict:
    cfg = _recipe(yaml.safe_load((PILOT / "configs" / "prelim01.yaml").read_text(encoding="utf-8")))
    out = root / "prelim01"
    cfg["paths"].update(paths, release_train=str(out / "release_train"), cohort=str(out / "cohort"),
                        cache=str(out / "cache"), pilot01_cohort=str(ref["root"] / "art" / "cohort"),
                        pilot01_cache=str(ref["root"] / "cache"), artifacts=str(out), ckpt=str(root / "ckpt"),
                        results=str(out / "results"))
    cfg["pilot01_inputs"] = {"n_rows": n_rows, "ordered_id_sha256": ordered}
    return _write_cfg(root / "prelim01.yaml", cfg)


def test_configs_share_the_pilot01_recipe():
    assert PR.recipe_matches(load_config(PILOT / "configs" / "prelim01.yaml"),
                             load_config(PILOT / "configs" / "pilot01.yaml"))
    assert RT.CHEXMASK_REQUIRED == tuple(chexmask.COLS)


def test_prelim01_paths_point_fits_at_rebuilt_inputs():
    p = load_config(PILOT / "configs" / "prelim01.yaml")["paths"]
    pilot = load_config(PILOT / "configs" / "pilot01.yaml")["paths"]
    for k in ("release_json", "master_table", "projection", "chexmask_csv", "images"):
        assert p[k] == pilot[k].replace("/workspace/data/", "/data/"), k
    assert p["cohort"] == "/artifacts/prelim01/cohort" and p["cache"] == "/artifacts/prelim01/cache"
    assert p["release_train"] == "/artifacts/prelim01/release_train" and "pilot_artifacts" not in p


# ----------------------------------------------------------------------------------------------- CheXmask reader
def test_chexmask_reader_never_reads_a_sealed_row(tmp_path, monkeypatch):
    rows = [("a.png", "0.9", "1 2", "3 4", "5 6", "10", "10", "x"),
            ("s.png", SEALED, SEALED, SEALED, SEALED, SEALED, SEALED, SEALED),
            ("b.png", "0.8", "1 3", "3 5", "5 7", "12", "11", ""),
            ("s.png", SEALED, "dup sealed ok", SEALED, SEALED, SEALED, SEALED, SEALED)]
    csv = tmp_path / "cm.csv"
    pd.DataFrame(rows, columns=[*chexmask.COLS, "Landmarks"]).to_csv(csv, index=False)
    reads, real = [], pd.read_csv

    def rec(*a, **k):
        df = real(*a, **k)
        if k.get("nrows") is None and k.get("usecols") != [RT.CHEXMASK_KEY]:
            reads.append(df)
        return df

    monkeypatch.setattr(pd, "read_csv", rec)
    got = RT.read_chexmask_trainonly(csv, {"b.png", "a.png", "missing.png"})
    monkeypatch.undo()
    assert got["ImageID"].tolist() == ["a.png", "b.png"] and list(got.columns) == list(RT.CHEXMASK_REQUIRED)
    assert len(reads) == 1 and SEALED not in reads[0].to_csv()


def test_chexmask_trainonly_then_extract_subset_equals_pilot_path(tmp_path):
    rows = [(f"i{k}.png", f"0.{k + 1}", f"{k + 1} 3", "2 2", "4 4", str(10 + k), "9", "lm") for k in range(9)]
    csv = tmp_path / "cm.csv"
    pd.DataFrame(rows, columns=[*chexmask.COLS, "Landmarks"]).to_csv(csv, index=False)
    ids = {"i1.png", "i4.png", "i8.png"}
    ref = chexmask.extract_subset(csv, ids, tmp_path / "ref.parquet", chunksize=2)
    RT.write_csv_atomic(RT.read_chexmask_trainonly(csv, ids), tmp_path / "train.csv")
    new = chexmask.extract_subset(tmp_path / "train.csv", ids, tmp_path / "new.parquet")
    pd.testing.assert_frame_equal(ref, new)


@pytest.mark.parametrize("case,code", [("dup", "CHEXMASK_DUPLICATE"), ("cols", "CHEXMASK_COLUMNS")])
def test_chexmask_reader_fails_closed(tmp_path, case, code):
    cols = list(chexmask.COLS) if case == "dup" else [c for c in chexmask.COLS if c != "Heart"]
    rows = [tuple(["a.png"] + ["1"] * (len(cols) - 1))] * 2
    pd.DataFrame(rows, columns=cols).to_csv(tmp_path / "cm.csv", index=False)
    with pytest.raises(RT.ExtractError) as e:
        RT.read_chexmask_trainonly(tmp_path / "cm.csv", {"a.png"})
    assert e.value.code == code


# ----------------------------------------------------------------------------------------------- containment
def test_paths_contained_refuses_escape_and_missing(tmp_path):
    root = tmp_path / "images"
    root.mkdir()
    (root / "a1.png").write_bytes(b"x")
    assert PR.paths_contained(root, ["a1.png"]) == (True, 0)
    assert PR.paths_contained(root, ["a1.png", "../a1.png", "/abs/a1.png", "sub/a1.png", "nope.png"]) == (False, 4)
    assert PR.paths_contained(tmp_path / "absent", ["a1.png"])[0] is False
    outside = tmp_path / "sealed.png"
    outside.write_bytes(b"y")
    try:
        (root / "b2.png").symlink_to(outside)
    except (OSError, NotImplementedError):
        return
    assert PR.paths_contained(root, ["a1.png", "b2.png"]) == (False, 1)


# ----------------------------------------------------------------------------------------------- C0 end to end
def test_c0_rebuild_equals_pilot01_recipe_and_binds_inputs(pilot_ref, tmp_path, monkeypatch):
    opened, cached = [], []
    real_open, real_cache = Image.open, imaging.build_cache

    def rec_open(fp, *a, **k):
        opened.append(Path(fp).name)
        return real_open(fp, *a, **k)

    def rec_cache(paths, *a, **k):
        cached.extend(Path(x).name for x in paths)
        return real_cache(paths, *a, **k)

    monkeypatch.setattr(Image, "open", rec_open)
    monkeypatch.setattr(imaging, "build_cache", rec_cache)
    tr = pilot_ref["tracked"]
    cfg = c0_cfg(pilot_ref, tmp_path, pilot_ref["paths"], tr["n_train_studies"], tr["ordered_id_sha256"])
    log = _Log()
    checks, rec, heads = PR.run_c0(cfg, tr, pilot_ref["tracked_sha"], 2, log, pilot_cfg=pilot_ref["pcfg"])
    assert "c0_stop" not in checks, checks
    assert all(PR.all_ok(v) for v in checks.values()), checks
    assert set(opened) == TRAIN_IMAGES and set(cached) == TRAIN_IMAGES and len(cached) == len(TRAIN_IMAGES)
    out = tmp_path / "prelim01"
    sha = {n: hashlib.sha256(f.read_bytes()).hexdigest() for n, f in {
        "cohort_Y": out / "cohort" / PR.COHORT_Y, "cohort_B": out / "cohort" / PR.COHORT_B,
        "heads_json": out / "cohort" / PR.HEADS, "canvas_index": out / "cache" / PR.INDEX}.items()}
    mm = np.load(out / "cache" / PR.CANVAS, mmap_mode="r")
    sha["canvas_payload"] = hashlib.sha256(np.ascontiguousarray(mm).tobytes()).hexdigest()
    assert rec["inputs"] == sha
    assert heads[0] == "Y_pcgr_core" and len(heads) > 1
    cmp_ = rec["pilot01_comparison_information_only"]
    assert all(cmp_["sha256_equal"].values()), cmp_
    assert cmp_["tables"]["cohort_Y_frame_equal"] and cmp_["tables"]["cohort_B_frame_equal"]
    assert cmp_["canvas"] == {"shape_equal": True, "payload_sha256_equal": True, "max_abs_diff": 0.0}
    assert all(rec["tracked_summary_comparison_information_only"].values())
    assert rec["release_train"]["split_study_counts"] == {"test": 1, "train": 7, "validation": 1}
    assert rec["rebuild"]["reused_outputs"] is False and rec["rebuild"]["decode_failures"] == 0
    assert not list(out.glob("*.partial"))
    text = json.dumps([checks, rec, log.lines], default=str)
    for s in [*TRAIN_IMAGES, *SEALED_IMAGES, "S1", "P1", json.dumps(str(tmp_path))[1:-1], tmp_path.as_posix(),
              "padchest_gr/", SEALED]:
        assert s not in text, s
    assert SEALED not in (out / "release_train" / RT.RELEASE_OUT).read_text(encoding="utf-8")

    # rerun: complete outputs and the extract are verified and reused; same inputs
    checks2, rec2, _ = PR.run_c0(cfg, tr, pilot_ref["tracked_sha"], 1, _Log(), pilot_cfg=pilot_ref["pcfg"])
    assert all(PR.all_ok(v) for v in checks2.values()), checks2
    assert rec2["inputs"] == rec["inputs"] and rec2["rebuild"]["reused_outputs"] and rec2["release_train"]["reused"]

    # a changed rebuilt file: the outputs are inconsistent, nothing is removed
    (out / "cohort" / PR.HEADS).write_text('{"heads": []}', encoding="utf-8")
    checks3, _, heads3 = PR.run_c0(cfg, tr, pilot_ref["tracked_sha"], 1, _Log(), pilot_cfg=pilot_ref["pcfg"])
    assert checks3["c0_stop"] == "stop C0_OUTPUTS_INCONSISTENT" and heads3 is None
    assert (out / "cohort" / PR.COHORT_Y).is_file() and (out / "cache" / PR.CANVAS).is_file()


@pytest.mark.parametrize("bad", ["../img_v1.png", "sub/img_s3.png", "missing.png"])
def test_c0_gate_failure_opens_no_png(pilot_ref, tmp_path, monkeypatch, bad):
    paths = make_sources(tmp_path, rename={"img_s3.png": bad})
    tr = dict(pilot_ref["tracked"])
    ids = sorted("padchest_gr/" + (bad if s[1] == "img_s3.png" else s[1]) for s in STUDIES if s[3] == "train")
    tr["ordered_id_sha256"] = hash_ids(ids)                  # only the image binding / containment can fail
    cfg = c0_cfg(pilot_ref, tmp_path, paths, len(ids), tr["ordered_id_sha256"])

    def boom(*a, **k):
        raise AssertionError("a PNG was opened after a failed gate")

    monkeypatch.setattr(Image, "open", boom)
    monkeypatch.setattr(imaging, "png_header", boom)
    monkeypatch.setattr(imaging, "decode", boom)
    monkeypatch.setattr(imaging, "build_cache", boom)
    checks, rec, heads = PR.run_c0(cfg, tr, pilot_ref["tracked_sha"], 1, _Log(), pilot_cfg=pilot_ref["pcfg"])
    assert checks["c0_stop"] == "stop PRE_DECODE_GATE_FAILED" and heads is None
    gate = checks["pre_decode_gate"]
    assert gate["image_paths_contained"] is False and gate["cohort_split_train_only"] is True
    assert gate["image_ids_bound_to_sample_ids"] is (bad == "missing.png")
    assert not (tmp_path / "prelim01" / "cohort").exists() and not (tmp_path / "prelim01" / "cache").exists()
    assert bad not in json.dumps([checks, rec], default=str)


def test_c0_recipe_drift_and_worker_cap_stop_first(pilot_ref, tmp_path):
    tr = pilot_ref["tracked"]
    cfg = c0_cfg(pilot_ref, tmp_path, pilot_ref["paths"], tr["n_train_studies"], tr["ordered_id_sha256"])
    checks, _, _ = PR.run_c0(cfg, tr, "", 1, _Log(), pilot_cfg={**pilot_ref["pcfg"], "folds": {}})
    assert checks["c0_stop"] == "stop RECIPE_DIFFERS"
    checks, _, _ = PR.run_c0(cfg, tr, "", 5, _Log(), pilot_cfg=pilot_ref["pcfg"])
    assert checks["c0_stop"] == "stop WORKERS_OUT_OF_RANGE"
    assert not (tmp_path / "prelim01").exists()
