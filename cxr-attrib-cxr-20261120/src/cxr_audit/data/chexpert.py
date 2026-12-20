"""CheXpert-v1.0: pretraining-only source (ADR-0004 decisions 5, 25, 31, 33 and 34; D25, D49, D51, D52).

Frontal (AP/PA) images of the train split of the full-resolution release, read in place from its four batch zips
(``configs/v4/pretraining.yaml``); the 14 observations with the CheXbert labels (``train_cheXbert.csv``, columns
read by name). Uncertain labels (-1) are masked out of the loss (U-Ignore) and blank (not mentioned) labels count as
negatives, as in Irvin et al. 2019 (decision 34; pretraining only, because CheXpert is never evaluated). Never in A,
B or T, not a study cohort. Images and canvases never leave the workstation (decision 31; ``cxr_audit.cloud.allowlist``).

The monitoring set is the radiologist-labelled validation split (``valid.csv`` inside batch 1), frontal AP/PA only.
Rows are ordered by zip (release order) and then by the member's offset in its zip, so S02 reads each zip once, front
to back. Row keys hold patient identifiers: they stay in local files and are never printed (SOP-02).
"""

from __future__ import annotations

import csv
import io
import json
import os
import re
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

OBSERVATIONS = ("No Finding", "Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity", "Lung Lesion", "Edema",
                "Consolidation", "Pneumonia", "Atelectasis", "Pneumothorax", "Pleural Effusion", "Pleural Other",
                "Fracture", "Support Devices")
COMPETITION = ("Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion")
TRAIN_LABELS = "train_cheXbert.csv"
VALID_LABELS = "valid.csv"                     # a member of batch 1 (radiologist labels)
RECEIPT = "/archive/acquisition/manifests/chexpert_release_check.json"   # scripts/data/verify_chexpert_release.py --full
_IMAGE = re.compile(r"(?:^|/)(?:(train|valid|test)/)?(patient\d+)/(study\d+)/(view\d+_(?:frontal|lateral)\.jpg)$")


def image_key(path: str) -> tuple[str | None, str] | None:
    """(split or None, ``patient/study/view``) of an image path, as in ``scripts/data/verify_chexpert_release.py``."""

    m = _IMAGE.search(path.replace("\\", "/"))
    return (m.group(1), f"{m.group(2)}/{m.group(3)}/{m.group(4)}") if m else None


def uignore_targets(labels: Any) -> tuple[np.ndarray, np.ndarray]:
    """(targets, mask) for the masked BCE of S05: 1 -> 1, 0 -> 0, blank (NaN) -> 0, -1 -> masked (U-Ignore).

    Any other code is an error. Blank counts as negative in pretraining only (decision 34; D52).
    """

    codes = np.asarray(labels, dtype=np.float64)
    if not (np.isnan(codes) | np.isin(codes, (1.0, 0.0, -1.0))).all():
        raise ValueError("CheXpert label codes must be 1, 0, -1 or blank")
    return (codes == 1.0).astype(np.float32), codes != -1.0


def _code(value: str) -> float:
    v = (value or "").strip()
    return float("nan") if v == "" else float(v)


def frontal_label_rows(handle: io.TextIOBase, split: str,
                       observations: Sequence[str] = OBSERVATIONS) -> dict[str, np.ndarray]:
    """``{key: codes}`` for the frontal AP/PA rows of one label table; label columns are read by name."""

    reader = csv.DictReader(handle)
    missing = [c for c in ("Path", "Frontal/Lateral", "AP/PA", *observations) if c not in (reader.fieldnames or [])]
    if missing:
        raise ValueError(f"label table lacks columns {missing}")
    out: dict[str, np.ndarray] = {}
    for row in reader:
        if (row["Frontal/Lateral"] or "").strip() != "Frontal" or (row["AP/PA"] or "").strip() not in ("AP", "PA"):
            continue
        key = image_key(row["Path"])
        if key is None or (key[0] or split) != split:
            raise ValueError(f"{split} label table: a path does not parse as a {split} image")
        if key[1] in out:
            raise ValueError(f"{split} label table: duplicate image row")
        out[key[1]] = np.array([_code(row[c]) for c in observations], dtype=np.float64)
    return out


@dataclass(frozen=True)
class Row:
    """One canvas row: its split, its key (local only), its zip and member, and its label codes."""

    split: str
    key: str
    zip_name: str
    member: str
    offset: int
    codes: tuple[float, ...]


def release_check(cfg: Mapping[str, Any], root: str | os.PathLike[str],
                  receipt: str | os.PathLike[str] = RECEIPT) -> dict[str, Any]:
    """Refuse unless the full-mode receipt passed, its SHA-256 values equal the pins and every size still matches.

    The receipt is the host's one sequential pass over every byte (``verify_chexpert_release.py --full``); the CRC-32
    of every member that S02 reads is checked again on the read itself (``zipfile``).
    """

    src = cfg["source"]
    pins: Mapping[str, str] = src["archive_sha256"]
    with open(receipt, encoding="utf-8") as fh:
        r = json.load(fh)
    if r.get("mode") != "full" or r.get("verdict") != "PASS" or r.get("problems"):
        raise PermissionError("the CheXpert release receipt is not a passing --full check")
    root = Path(root)
    for name, digest in pins.items():
        entry = r["files"].get(name) or {}
        if entry.get("sha256") != digest:
            raise PermissionError(f"{name}: the receipt's SHA-256 differs from the pinned value")
        size = (root / name).stat().st_size
        if size != entry.get("bytes"):
            raise PermissionError(f"{name}: {size} bytes on disk, {entry.get('bytes')} in the receipt")
    from cxr_audit.provenance.hashing import sha256_file

    return {"receipt": str(receipt), "receipt_sha256": sha256_file(receipt), "receipt_checked_at_utc":
            r.get("checked_at_utc"), "files": len(pins), "sizes_match": True, "sha256_match_pins": True}


def load_rows(cfg: Mapping[str, Any], root: str | os.PathLike[str]) -> list[Row]:
    """Train (CheXbert) and valid (radiologist) frontal AP/PA rows in zip order and member-offset order.

    Refuses when a count differs from ``source.expected_counts`` or a labelled image is missing from the zips.
    """

    root = Path(root)
    files = cfg["source"]["archive_files"]
    zips = [f for f in files if f.endswith(".zip")]
    obs = tuple(cfg["data"]["observations"])
    if obs != OBSERVATIONS:
        raise ValueError("configs/v4/pretraining.yaml data.observations differs from OBSERVATIONS")
    with open(root / TRAIN_LABELS, encoding="utf-8-sig", newline="") as fh:
        labels = {"train": frontal_label_rows(fh, "train", obs)}
    rows: list[Row] = []
    for zi_name in zips:
        with zipfile.ZipFile(root / zi_name) as zf:
            infos = [zi for zi in zf.infolist() if not zi.is_dir()]
            if zi_name == zips[0]:
                member = next(zi for zi in infos if zi.filename.rsplit("/", 1)[-1] == VALID_LABELS)
                with zf.open(member) as raw:
                    labels["valid"] = frontal_label_rows(io.TextIOWrapper(raw, encoding="utf-8-sig", newline=""),
                                                         "valid", obs)
            for zi in sorted(infos, key=lambda z: z.header_offset):
                key = image_key(zi.filename)
                if key is None:
                    continue
                split = key[0] or "train"
                codes = labels.get(split, {}).pop(key[1], None)
                if codes is not None:
                    rows.append(Row(split, key[1], zi_name, zi.filename, zi.header_offset, tuple(codes.tolist())))
    left = {s: len(v) for s, v in labels.items() if v}
    if left:
        raise ValueError(f"labelled frontal images missing from the zips: {left}")
    want = cfg["source"]["expected_counts"]
    got = {"train_frontal_ap_pa": sum(r.split == "train" for r in rows),
           "train_frontal_ap_pa_patients": len({r.key.split("/", 1)[0] for r in rows if r.split == "train"}),
           "valid_frontal_ap_pa": sum(r.split == "valid" for r in rows)}
    bad = {k: (v, want[k]) for k, v in got.items() if v != want[k]}
    if bad:
        raise ValueError(f"CheXpert counts differ from source.expected_counts (got, expected): {bad}")
    return rows


def frontal_train_rows(**options: Any) -> Any:
    """Train-split frontal (AP/PA) rows of the CheXpert release (see :func:`load_rows`)."""

    from cxr_audit.config import load_v4

    cfg = load_v4("pretraining")
    return [r for r in load_rows(cfg, options.get("root") or cfg["source"]["container_dir"]) if r.split == "train"]
