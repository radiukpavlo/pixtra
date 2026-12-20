"""scripts/data/verify_chexpert_release.py on a synthetic four-zip release: it passes, catches damage, prints no IDs."""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import io
import json
import struct
import zipfile

import pytest
from conftest import REPO

yaml = pytest.importorskip("yaml")

_spec = importlib.util.spec_from_file_location("verify_chexpert_release",
                                               REPO / "scripts" / "data" / "verify_chexpert_release.py")
vcr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vcr)

JPEG = b"\xff\xd8" + bytes(range(256)) * 8 + b"\xff\xd9"
BATCH = {2: [1, 2], 3: [3, 4], 4: [5, 6]}          # train patients per batch; patient 7 is the validation patient


def _table(paths: list[tuple[str, str]], chexbert_order: bool) -> str:
    obs = list(vcr.OBSERVATIONS)
    if chexbert_order:                              # train_cheXbert.csv puts No Finding last
        obs = obs[1:] + obs[:1]
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["Path", "Sex", "Age", "Frontal/Lateral", "AP/PA", *obs])
    for path, view in paths:
        w.writerow([path, "Female", "60", view, "AP" if view == "Frontal" else "", *(["1.0", "", "0.0", "-1.0"] * 4)[:14]])
    return buf.getvalue()


def make_release(root):
    root.mkdir()
    views = [("view1_frontal.jpg", "Frontal"), ("view2_lateral.jpg", "Lateral")]
    train = [(f"CheXpert-v1.0/train/patient{p:05d}/study1/{v}", fl) for ps in BATCH.values() for p in ps for v, fl in views]
    valid = [("CheXpert-v1.0/valid/patient00007/study1/view1_frontal.jpg", "Frontal")]
    b1 = "CheXpert-v1.0 batch 1 (validate & csv)"
    with zipfile.ZipFile(root / vcr.ARCHIVE_FILES[0], "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"{b1}/valid/patient00007/study1/view1_frontal.jpg", JPEG)
        zf.writestr(f"{b1}/train.csv", _table(train, False))
        zf.writestr(f"{b1}/valid.csv", _table(valid, False))
    for b, patients in BATCH.items():
        method = zipfile.ZIP_STORED if b == 2 else zipfile.ZIP_DEFLATED
        name = vcr.ARCHIVE_FILES[b - 1]
        with zipfile.ZipFile(root / name, "w", method) as zf:
            for p in patients:
                zf.writestr(f"{name[:-4]}/patient{p:05d}/", b"")      # folder entries, as in the real release
                for v, _ in views:
                    zf.writestr(f"{name[:-4]}/patient{p:05d}/study1/{v}", JPEG)
    (root / "train_cheXbert.csv").write_text(_table(train, True), encoding="utf-8")
    (root / "train_visualCheXbert.csv").write_text(_table(train, True), encoding="utf-8")
    (root / "README.md").write_text("synthetic\n", encoding="utf-8")
    return root


def test_names_match_the_pretraining_config():
    p = yaml.safe_load((REPO / "configs" / "v4" / "pretraining.yaml").read_text(encoding="utf-8"))
    assert vcr.ARCHIVE_FILES == tuple(p["source"]["archive_files"])
    assert vcr.OBSERVATIONS == tuple(p["data"]["observations"])


def test_compose_mounts_the_release_read_only():
    p = yaml.safe_load((REPO / "configs" / "v4" / "pretraining.yaml").read_text(encoding="utf-8"))
    compose = yaml.safe_load((REPO / "compose.yaml").read_text(encoding="utf-8"))
    mounts = [v for v in compose["x-workspace"]["volumes"] if v.get("target") == p["source"]["container_dir"]]
    assert mounts == [{"type": "bind", "source": p["source"]["archive_dir"], "target": "/chexpert", "read_only": True}]


def test_synthetic_release_passes_and_prints_no_identifiers(tmp_path, capsys):
    root = make_release(tmp_path / "release")
    out, sums = tmp_path / "receipt.json", tmp_path / "release.sha256"
    assert vcr.main([str(root), "--full", "--out", str(out), "--sums", str(sums)]) == 0
    r = json.loads(out.read_text(encoding="utf-8"))
    assert r["verdict"] == "PASS" and r["problems"] == []
    assert r["files"]["README.md"]["sha256"] == hashlib.sha256(b"synthetic\n").hexdigest()
    assert sum(z["images"] for z in r["zips"].values()) == 13
    assert all(z["stream"]["members_checked"] == z["members"] for z in r["zips"].values())
    assert sum(z["directories"] for z in r["zips"].values()) == 6
    t = r["labels"]["train_cheXbert.csv"]
    assert (t["rows"], t["patients"], t["frontal_ap_or_pa"], t["paths_not_in_zips"]) == (12, 6, 6, 0)
    assert r["labels"]["valid.csv"]["frontal_ap_or_pa"] == 1
    text = out.read_text(encoding="utf-8") + capsys.readouterr().out
    assert "patient0" not in text and "study1" not in text and "patient#/study#/view#_frontal.jpg" in text
    assert vcr.main([str(root), "--full", "--expect", str(sums), "--out", str(out)]) == 0
    sums.write_text(sums.read_text(encoding="utf-8").replace(r["files"]["README.md"]["sha256"], "0" * 64), encoding="utf-8")
    assert vcr.main([str(root), "--full", "--expect", str(sums), "--out", str(out)]) == 1


def test_damage_and_partials_fail(tmp_path):
    root = make_release(tmp_path / "release")
    path = root / vcr.ARCHIVE_FILES[1]                 # stored members: flip one data byte after the SOI marker
    zi = next(z for z in zipfile.ZipFile(path).infolist() if not z.is_dir())
    data = bytearray(path.read_bytes())
    nlen, xlen = struct.unpack("<2H", data[zi.header_offset + 26:zi.header_offset + 30])
    data[zi.header_offset + 30 + nlen + xlen + 10] ^= 0xFF
    path.chmod(0o644)
    path.write_bytes(bytes(data))
    (root / "train_cheXbert.csv.azDownload-1").write_bytes(b"")
    (root / "README.md").unlink()
    out = tmp_path / "receipt.json"
    assert vcr.main([str(root), "--full", "--out", str(out)]) == 1
    r = json.loads(out.read_text(encoding="utf-8"))
    assert r["zips"][path.name]["stream"]["crc_mismatches"] == 1
    assert "missing: README.md" in r["problems"]
    assert any("AzCopy partial" in p for p in r["problems"])
