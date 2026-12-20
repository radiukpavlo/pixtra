"""Verify the CheXpert-v1.0 release copied from the Stanford AIMI portal (ADR-0004 decision 33; D51).

The release is four batch zips plus label files in one read-only folder (`configs/v4/pretraining.yaml`,
`source.archive_dir`). Nothing is unpacked. The output holds aggregates only: file names, sizes, SHA-256, member
counts, path templates with every digit run masked as `#`, and label-value counts. It never holds a member path, a
patient or study identifier or a data row, so it may be shown to an agent (SOP-02).

    python -I scripts/data/verify_chexpert_release.py __PIXTRA_DRIVE_ROOT_4EAC808749FA__/cxr-chexpert --out __PIXTRA_DRIVE_ROOT_82179DA17054__/cxr-archive/acquisition/manifests/chexpert_release_check.json
    python -I scripts/data/verify_chexpert_release.py __PIXTRA_DRIVE_ROOT_4EAC808749FA__/cxr-chexpert --full --out ... --sums ...

The quick mode reads the zips' central directories and the four label tables (`train_cheXbert.csv`,
`train_visualCheXbert.csv`, and `train.csv` and `valid.csv` inside batch 1) and checks that every labelled path is an
image member. `--full` adds one sequential pass over every byte (about 45 minutes for 471 GB on the workstation's
HDD): the SHA-256 of each file and, for each zip member, its local header, CRC-32, declared size and JPEG SOI marker.
`--expect` compares the SHA-256 values with a pinned list in the format `--sums` writes (the values of the
config's `source.archive_sha256`). Exit status 0 means every check passed.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import re
import struct
import sys
import time
import zipfile
import zlib
from collections import Counter
from pathlib import Path

ARCHIVE_FILES = (
    "CheXpert-v1.0 batch 1 (validate & csv).zip",
    "CheXpert-v1.0 batch 2 (train 1).zip",
    "CheXpert-v1.0 batch 3 (train 2).zip",
    "CheXpert-v1.0 batch 4 (train 3).zip",
    "train_cheXbert.csv",
    "train_visualCheXbert.csv",
    "README.md",
)
OBSERVATIONS = (
    "No Finding", "Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity", "Lung Lesion", "Edema",
    "Consolidation", "Pneumonia", "Atelectasis", "Pneumothorax", "Pleural Effusion", "Pleural Other", "Fracture",
    "Support Devices",
)
TOP_LABELS = {"train_cheXbert.csv": "train", "train_visualCheXbert.csv": "train"}
ZIPPED_LABELS = {"train.csv": "train", "valid.csv": "valid"}   # basenames of members of batch 1
IMAGE = re.compile(r"(?:^|/)(?:(train|valid|test)/)?(patient\d+)/(study\d+)/(view\d+_(?:frontal|lateral)\.jpg)$")
CHUNK = 8 << 20


def mask(text: str) -> str:
    return re.sub(r"\d+", "#", text)


def image_key(path: str):
    """(split or None, patient/study/view) for an image path, or None."""
    m = IMAGE.search(path.replace("\\", "/"))
    return (m.group(1), f"{m.group(2)}/{m.group(3)}/{m.group(4)}") if m else None


def inventory(root: Path, problems: list[str]) -> dict:
    present = {p.name: p for p in root.iterdir()} if root.is_dir() else {}
    if not present:
        problems.append(f"folder missing or empty: {root}")
    files = {}
    for name in ARCHIVE_FILES:
        p = present.get(name)
        if p is None or not p.is_file():
            problems.append(f"missing: {name}")
            continue
        files[name] = {"bytes": p.stat().st_size, "sha256": None}
        if files[name]["bytes"] == 0:
            problems.append(f"empty: {name}")
    for name in sorted(set(present) - set(ARCHIVE_FILES)):
        problems.append(f"unexpected entry: {mask(name)}" + (" (AzCopy partial)" if ".azDownload" in name else ""))
    return files


def zip_index(path: Path, images: dict, problems: list[str]) -> dict:
    with zipfile.ZipFile(path) as zf:
        infos = zf.infolist()
        names = Counter(zi.filename for zi in infos)
        files = [zi for zi in infos if not zi.is_dir()]
        n_img = 0
        for zi in files:
            key = image_key(zi.filename)
            if key:
                n_img += 1
                if key[1] in images:
                    problems.append(f"{path.name}: image present twice in the release")
                images[key[1]] = (key[0], path.name)
        stats = {
            "members": len(infos), "directories": len(infos) - len(files), "files": len(files), "images": n_img,
            "duplicate_names": sum(c - 1 for c in names.values() if c > 1),
            "encrypted": sum(1 for zi in infos if zi.flag_bits & 0x1),
            "methods": dict(Counter({0: "stored", 8: "deflated"}.get(zi.compress_type, str(zi.compress_type))
                                    for zi in files)),
            "uncompressed_bytes": sum(zi.file_size for zi in files),
            "compressed_bytes": sum(zi.compress_size for zi in files),
            "empty_files": sum(1 for zi in files if zi.file_size == 0),
            "templates": dict(Counter(mask(zi.filename) for zi in files).most_common(12)),
            "label_members": sorted(zi.filename.rsplit("/", 1)[-1] for zi in files
                                    if zi.filename.rsplit("/", 1)[-1] in ZIPPED_LABELS),
        }
    for k in ("duplicate_names", "encrypted"):
        if stats[k]:
            problems.append(f"{path.name}: {stats[k]} {k.replace('_', ' ')}")
    return stats


def value_class(v: str) -> str:
    v = v.strip()
    if v == "":
        return "blank"
    try:
        f = float(v)
    except ValueError:
        return "other"
    return {1.0: "1", 0.0: "0", -1.0: "-1"}.get(f, "other")


def label_table(name: str, fh, split: str, images: dict, problems: list[str]) -> tuple[dict, set]:
    reader = csv.DictReader(fh)
    cols = reader.fieldnames or []
    missing = [c for c in ("Path", "Frontal/Lateral", "AP/PA", *OBSERVATIONS) if c not in cols]
    if missing:
        problems.append(f"{name}: missing columns {missing}")
    obs = [c for c in OBSERVATIONS if c in cols]
    values = {c: Counter() for c in obs}
    views, appa, frontal_appa = Counter(), Counter(), Counter()
    keys, patients, studies, f_patients, f_studies = set(), set(), set(), set(), set()
    rows = unparsed = unmatched = wrong_split = duplicates = 0
    for row in reader:
        rows += 1
        for c in obs:
            values[c][value_class(row.get(c) or "")] += 1
        view, ap = (row.get("Frontal/Lateral") or "").strip(), (row.get("AP/PA") or "").strip()
        views[view or "blank"] += 1
        appa[ap or "blank"] += 1
        if view == "Frontal":
            frontal_appa[ap or "blank"] += 1
        key = image_key(row.get("Path") or "")
        if key is None:
            unparsed += 1
            continue
        if key[1] in keys:
            duplicates += 1
        keys.add(key[1])
        patients.add(key[1].split("/", 1)[0])
        studies.add(key[1].rsplit("/", 1)[0])
        if view == "Frontal" and ap in ("AP", "PA"):
            f_patients.add(key[1].split("/", 1)[0])
            f_studies.add(key[1].rsplit("/", 1)[0])
        hit = images.get(key[1])
        if hit is None:
            unmatched += 1
        elif (key[0] or split) != (hit[0] or split):
            wrong_split += 1
    stats = {
        "columns": cols, "rows": rows, "patients": len(patients), "studies": len(studies),
        "frontal_lateral": dict(views), "ap_pa": dict(appa), "frontal_ap_pa": dict(frontal_appa),
        "frontal_ap_or_pa": frontal_appa["AP"] + frontal_appa["PA"],
        "frontal_ap_or_pa_patients": len(f_patients), "frontal_ap_or_pa_studies": len(f_studies),
        "unparsed_paths": unparsed, "duplicate_rows": duplicates, "paths_not_in_zips": unmatched,
        "split_mismatches": wrong_split,
        "observations": {c: dict(values[c]) for c in obs},
    }
    for k in ("unparsed_paths", "duplicate_rows", "paths_not_in_zips", "split_mismatches"):
        if stats[k]:
            problems.append(f"{name}: {stats[k]} {k.replace('_', ' ')}")
    bad = {c: v["other"] for c, v in values.items() if v["other"]}
    if bad:
        problems.append(f"{name}: values outside 1/0/-1/blank in {sorted(bad)}")
    return stats, keys


def labels(root: Path, images: dict, problems: list[str]) -> dict:
    out, keysets = {}, {}
    for name, split in TOP_LABELS.items():
        if (root / name).is_file():
            with open(root / name, encoding="utf-8-sig", newline="") as fh:
                out[name], keysets[name] = label_table(name, fh, split, images, problems)
    batch1 = root / ARCHIVE_FILES[0]
    if batch1.is_file():
        with zipfile.ZipFile(batch1) as zf:
            members = {zi.filename.rsplit("/", 1)[-1]: zi for zi in zf.infolist() if not zi.is_dir()}
            for name, split in ZIPPED_LABELS.items():
                if name not in members:
                    problems.append(f"{batch1.name}: no {name}")
                    continue
                with zf.open(members[name]) as raw:
                    fh = io.TextIOWrapper(raw, encoding="utf-8-sig", newline="")
                    out[name], keysets[name] = label_table(name, fh, split, images, problems)
    cross = {}
    if "train.csv" in keysets:
        ref = keysets["train.csv"]
        for name in TOP_LABELS:
            if name in keysets:
                cross[f"{name} vs train.csv"] = {"common": len(keysets[name] & ref),
                                                  f"only_in_{name}": len(keysets[name] - ref),
                                                  "only_in_train.csv": len(ref - keysets[name])}
    labelled = set().union(*keysets.values()) if keysets else set()
    unlabelled = Counter(split or "unknown" for key, (split, _) in images.items() if key not in labelled)
    cross["images_without_any_label_row"] = dict(unlabelled)
    return {"tables": out, "cross": cross}


def stream_check(path: Path, infos: list | None, progress) -> tuple[str, dict]:
    """SHA-256 of the file in one sequential pass; for a zip, every member's local header, CRC-32 and size too."""
    h = hashlib.sha256()
    stats = Counter()
    size = path.stat().st_size
    pos = 0
    with open(path, "rb", buffering=0) as raw:
        f = io.BufferedReader(raw, buffer_size=CHUNK)

        def read(n: int) -> bytes:
            nonlocal pos
            b = f.read(n)
            if len(b) != n:
                raise EOFError(f"{path.name}: file ends early")
            h.update(b)
            pos += n
            progress(pos)
            return b

        def skip(n: int) -> None:
            while n > 0:
                n -= len(read(min(n, CHUNK)))

        for zi in sorted(infos or [], key=lambda z: z.header_offset):
            if zi.header_offset < pos:
                stats["overlapping_members"] += 1
                continue
            skip(zi.header_offset - pos)                  # data descriptors and any gap
            sig, _v, _fl, method, _t, _d, _c, _cs, _us, nlen, xlen = struct.unpack("<4s5H3L2H", read(30))
            if sig != b"PK\x03\x04":
                stats["bad_local_headers"] += 1
                continue
            enc = "utf-8" if zi.flag_bits & 0x800 else "cp437"
            if read(nlen) != zi.orig_filename.encode(enc):
                stats["local_name_mismatches"] += 1
            skip(xlen)
            if method != zi.compress_type or method not in (0, 8):
                stats["method_problems"] += 1
                skip(zi.compress_size)
                continue
            d = zlib.decompressobj(-15) if method == 8 else None
            crc = n_out = 0
            head = b""
            left = zi.compress_size
            while left:
                b = read(min(left, CHUNK))
                left -= len(b)
                if d:
                    b = d.decompress(b)
                crc, n_out = zlib.crc32(b, crc), n_out + len(b)
                head = (head + b[:2])[:2]
            if d:
                b = d.flush()
                crc, n_out = zlib.crc32(b, crc), n_out + len(b)
            stats["crc_mismatches"] += crc != zi.CRC
            stats["size_mismatches"] += n_out != zi.file_size
            if zi.filename.lower().endswith(".jpg"):
                stats["jpeg_checked"] += 1
                stats["jpeg_without_soi"] += head != b"\xff\xd8"
            stats["members_checked"] += 1
        skip(size - pos)
        if f.read(1):
            stats["bytes_after_expected_end"] += 1
    return h.hexdigest(), {k: stats[k] for k in sorted(stats)}


class Progress:
    def __init__(self, total: int):
        self.total, self.done_before, self.t0, self.next = total, 0, time.monotonic(), 0

    def file(self, offset: int):
        self.done_before = offset

    def __call__(self, pos: int):
        done = self.done_before + pos
        if done >= self.next:
            rate = done / max(time.monotonic() - self.t0, 1e-9)
            eta = (self.total - done) / max(rate, 1)
            print(f"  {done / 1e9:7.1f} / {self.total / 1e9:.1f} GB  {rate / 1e6:6.1f} MB/s  ETA {eta / 60:5.1f} min",
                  file=sys.stderr, flush=True)
            self.next = done + 10 * 10 ** 9


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("root", type=Path)
    ap.add_argument("--full", action="store_true", help="hash every file and check every member's CRC-32")
    ap.add_argument("--expect", type=Path, help="'<sha256>  <name>' lines to compare with (needs --full)")
    ap.add_argument("--out", type=Path, help="write the JSON receipt here")
    ap.add_argument("--sums", type=Path, help="write '<sha256>  <name>' lines here (needs --full)")
    a = ap.parse_args(argv)
    problems: list[str] = []
    files = inventory(a.root, problems)
    images: dict = {}
    zips = {n: zip_index(a.root / n, images, problems) for n in ARCHIVE_FILES if n.endswith(".zip") and n in files}
    lab = labels(a.root, images, problems)
    if a.full:
        prog = Progress(sum(v["bytes"] for v in files.values()))
        done = 0
        for name, rec in files.items():
            prog.file(done)
            infos = zipfile.ZipFile(a.root / name).infolist() if name.endswith(".zip") else None
            rec["sha256"], st = stream_check(a.root / name, infos, prog)
            if infos is not None:
                zips[name]["stream"] = st
                bad = {k: v for k, v in st.items() if v and k not in ("members_checked", "jpeg_checked")}
                if bad or st.get("members_checked", 0) != zips[name]["members"]:   # folder entries included
                    problems.append(f"{name}: stream check {bad or 'incomplete'}")
            done += rec["bytes"]
        if a.expect:
            pairs = (line.split(None, 1) for line in a.expect.read_text(encoding="utf-8").splitlines() if line.strip())
            want = {name.strip().lstrip("*"): digest.lower() for digest, name in pairs}
            for name, rec in files.items():
                if want.get(name) != rec["sha256"]:
                    problems.append(f"{name}: SHA-256 differs from the pinned value")
    receipt = {
        "tool": "scripts/data/verify_chexpert_release.py", "mode": "full" if a.full else "quick",
        "checked_at_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "archive_dir": a.root.as_posix(), "total_bytes": sum(v["bytes"] for v in files.values()),
        "files": files, "zips": zips, "labels": lab["tables"], "cross": lab["cross"],
        "problems": problems, "verdict": "PASS" if not problems else "FAIL",
    }
    text = json.dumps(receipt, indent=1, ensure_ascii=False)
    if a.out:
        a.out.write_text(text + "\n", encoding="utf-8")
    if a.sums and a.full:
        a.sums.write_text("".join(f"{r['sha256']}  {n}\n" for n, r in files.items()), encoding="utf-8")
    print(text if not a.out else summary(receipt))
    return 0 if not problems else 1


def summary(r: dict) -> str:
    lines = [f"verdict {r['verdict']} ({r['mode']}): {len(r['files'])} files, {r['total_bytes']} bytes"]
    lines += [f"  {n}: {v['bytes']} bytes, sha256 {v['sha256'] or '-'}" for n, v in r["files"].items()]
    for n, z in r["zips"].items():
        lines.append(f"  zip {n}: {z['files']} files, {z['images']} images, {z['methods']}, labels {z['label_members']}"
                     + (f", stream {z['stream']}" if "stream" in z else ""))
    for n, t in r["labels"].items():
        lines.append(f"  labels {n}: {t['rows']} rows, {t['patients']} patients, {t['studies']} studies, "
                     f"frontal AP/PA {t['frontal_ap_or_pa']}, paths not in zips {t['paths_not_in_zips']}")
    lines.append(f"  cross {r['cross']}")
    lines += [f"  PROBLEM {p}" for p in r["problems"]]
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
