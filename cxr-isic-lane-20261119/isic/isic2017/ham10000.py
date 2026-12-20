"""HAM10000 external evaluation of the frozen ISIC 2017 seed 1 full-train models (PI FINAL 20261121-2011 decision 2,
PI FINAL 20261121-2038; plan 20261121-181816Z with addendum 1 183055Z; Claude main 183841Z). Exploratory, post hoc.

Two jobs, in this order, each run once:

* J1 (``steps/ham_audit.py``), LABEL-FREE: the raw files re-hash to their pins; the two image archives and the mask
  archive are extracted (``extract``; the metadata file, which holds the labels, is never opened); the HAM cache is
  built with the ISIC 2017 adapter functions unchanged (512 canvas and geometry, the lesion coverage at 64 x 64, the
  centre-point lesion hit, the 256-bit D4 difference hash; ``build_cache``); every HAM image is compared with ALL
  ISIC 2017 images through the label-free ISIC hash arrays only (``audit_links``: ``adapter.d4_distance``, the minimum
  Hamming distance over the 64 orientation pairs, linked at ``grouping.max_hamming`` = 10 of the frozen config). No
  ISIC image is decoded and no ISIC label is read; for the test split only ``cache/test_dhash_d4.npy`` is read
  (ruling (i) 151557Z) and the test cache receipt is bound by its file hash only (``isic_hash_arrays``). Output: the
  aggregate ``DHASH_AUDIT_SUMMARY.json`` (ruling (i) calls it HAM_AUDIT.json: the same file); the per-image link
  matrix stays in ``records/``.
* J2 (``steps/ham_external.py``): admission, the STARTED record, and only then the labels (``read_labels``, which
  refuses unless the audit summary exists and equals the hash pinned in the go); inference of the four frozen seed 1
  full-train models (variant ``full``, identity view, Grad-CAM and the exact grid maps) and the estimates
  (``subset_estimates``: ``analysis.classification`` and ``analysis.localisation`` unchanged, every entry they return
  kept), on the NON-LINKED images (primary) and the full set (sensitivity), with the lesion_id-clustered group
  bootstrap of ``analysis.bootstrap`` (frozen replicate count and seed). Outputs: ``HAM_RESULTS.json`` (aggregates
  only), ``HAM_RECEIPT.json`` (the pipeline's receipt form) and the COMPLETED record.

Write guards (``WriteGuard``): every write goes under ``<root>/ham10000/{extracted,cache,records}``,
``<results>/external_ham10000`` or the two HAM sealing records, and is create-only. Never written: anything else
(``ham10000/raw``, the ISIC caches, code, frozen artifacts, other results, the ISIC sealing records). No image, mask,
map, per-image row, id, label vector or link vector is written to a path that is copied off the cluster. HAM10000 is
CC BY-NC 4.0: analysis only, never in a figure (PI FINAL 2010)."""
from __future__ import annotations

import csv
import hashlib
import json
import re
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from PIL import Image

from . import adapter as AD
from . import analysis as AN
from . import cache as C
from .common import (
    array_payload_sha256,
    atomic_write_json,
    code_sha256,
    file_sha256,
    hash_ids,
    now_utc,
)

CONFIG_SCHEMA = "isic2017.ham10000_config/1"
CACHE_SCHEMA = "isic2017.ham10000_cache_receipt/1"
AUDIT_SCHEMA = "isic2017.ham10000_dhash_audit/1"
RESULTS_SCHEMA = "isic2017.ham10000_results/1"
RECEIPT_SCHEMA = "isic2017.ham10000_receipt/1"
RECORD_SCHEMA = "isic2017.ham10000_record/1"
LABEL = "exploratory, post hoc; not a registered test"
POINT = "ham10000"
AUDIT_SUMMARY = "DHASH_AUDIT_SUMMARY.json"
RESULTS = "HAM_RESULTS.json"
RECEIPT = "HAM_RECEIPT.json"
CACHE_RECEIPT = "HAM_CACHE_RECEIPT.json"
STARTED = "HAM_EXTERNAL_STARTED.json"
COMPLETED = "HAM_EXTERNAL_COMPLETED.json"
LINKS = "ham_links.npz"
ISIC_SPLITS = ("train", "validation", "test")
SUBSETS = ("non_linked", "full")
ARCHIVES = {"images_part_1": ".jpg", "images_part_2": ".jpg", "masks": ".png"}
CACHE_MEMBERS = ("ham_index.parquet", "ham_canvas_512.npy", "ham_lesion_cov64.npy", "ham_centre_hits.npy",
                 "ham_dhash_d4.npy", "ham_geometry.parquet")
HASH_WORD = "dhash_d4_256"
MODEL_WORD = "full-train model, identity view"
NE_GAP_EXACT = "no exact grid map in a GAP cell"
NE_EMPTY = "the subset has no image (n_images 0)"
NE_SK = ("not evaluated: HAM10000's bkl class mixes seborrheic keratosis with solar lentigo and lichen planus-like "
         "keratosis, so it is not the ISIC 2017 seborrheic keratosis label (ruling (ii) 151557Z)")
NE_PATTERN = "not estimable: HAM10000 has no dermoscopic pattern annotation"
NE_RULES = "not run: rule fidelity and coverage need the rulebook, which this evaluation does not run (PI FINAL 2038)"
CODE_FILES = ["isic/isic2017/ham10000.py", "isic/steps/ham_audit.py", "isic/steps/ham_external.py",
              "isic/scripts/ham_results_check.py", "isic/configs/isic2017_ham10000.yaml",
              "isic/isic2017/adapter.py", "isic/isic2017/cache.py", "isic/isic2017/analysis.py",
              "isic/isic2017/infer.py", "isic/isic2017/evaluate.py", "isic/isic2017/train.py",
              "isic/isic2017/common.py", "isic/isic2017/sealing.py"]


class HamStop(RuntimeError):
    """A HAM10000 refusal: a failed pin, guard, admission or integrity check. Nothing further runs."""


# ------------------------------------------------------------------------------------------------ config and paths
def load_ham_config(path: str | Path) -> tuple[dict, str]:
    """The HAM config and the SHA-256 of its bytes; refuses another schema or a missing key."""
    raw = Path(path).read_bytes()
    doc = yaml.safe_load(raw)
    need = {"schema", "label", "dir", "results_dir", "expected_images", "raw", "mask_suffix", "ignored_members",
            "metadata_columns", "melanoma_dx", "cells", "variant", "subsets", "audit_chunk", "cache_workers"}
    if not isinstance(doc, dict) or doc.get("schema") != CONFIG_SCHEMA or need - set(doc):
        raise HamStop("the HAM config has another schema or misses a key")
    if set(doc["raw"]) != {*ARCHIVES, "metadata"}:
        raise HamStop("the HAM config must pin exactly the two image archives, the mask archive and the metadata")
    if doc["variant"] != "full" or doc["subsets"] != {"primary": "non_linked", "sensitivity": "full"}:
        raise HamStop("the HAM config differs from the ruled variant or analysis sets (CM 183841Z; PI FINAL 2038)")
    return doc, hashlib.sha256(raw).hexdigest()


def ham_paths(cfg: dict, hcfg: dict) -> dict[str, Path]:
    root = Path(cfg["paths"]["root"]) / hcfg["dir"]
    seal = Path(cfg["paths"]["artifacts"]) / "sealing"
    return {"root": root, "raw": root / "raw", "extracted": root / "extracted", "cache": root / "cache",
            "records": root / "records", "cells": root / "records" / "cells",
            "results": Path(cfg["paths"]["results"]) / hcfg["results_dir"],
            "started": seal / STARTED, "completed": seal / COMPLETED}


class WriteGuard:
    """Create-only writes under the allowed HAM folders and the two HAM sealing records; any other path refuses."""

    def __init__(self, paths: dict[str, Path]):
        self.dirs = [paths[k].resolve() for k in ("extracted", "cache", "records", "results")]
        self.files = {paths["started"].resolve(), paths["completed"].resolve()}

    def allowed(self, path: str | Path) -> bool:
        p = Path(path).resolve()
        return p in self.files or any(d == p or d in p.parents for d in self.dirs)

    def new(self, path: str | Path) -> Path:
        """``path`` if it may be written now: inside an allowed place and absent (create-only); else HamStop."""
        p = Path(path)
        if not self.allowed(p):
            raise HamStop(f"write refused outside the HAM output paths: {p}")
        if p.exists():
            raise HamStop(f"{p.name} exists; HAM outputs are create-only")
        return p


def write_json(guard: WriteGuard, path: Path, obj: Any) -> str:
    atomic_write_json(guard.new(path), obj)
    return file_sha256(path)


def verify_raw(paths: dict[str, Path], hcfg: dict, keys=(*ARCHIVES, "metadata")) -> dict[str, str]:
    """Each named raw file exists with its pinned size and SHA-256 (addendum 181334Z; copy 184819Z)."""
    out = {}
    for k in keys:
        pin = hcfg["raw"][k]
        f = paths["raw"] / pin["name"]
        if not f.is_file() or f.stat().st_size != int(pin["bytes"]) or file_sha256(f) != pin["sha256"]:
            raise HamStop(f"{pin['name']}: missing or differs from its pin")
        out[pin["name"]] = pin["sha256"]
    return out


# ------------------------------------------------------------------------------------------------ J1: extract, cache
def _unsafe(name: str) -> bool:
    p = Path(name)
    return name.startswith(("/", "\\")) or p.is_absolute() or ".." in p.parts or ":" in name


def extract(paths: dict[str, Path], hcfg: dict, guard: WriteGuard) -> dict[str, int]:
    """Extract the two image archives and the mask archive into ``extracted/<key>/`` (never the metadata). Members
    under an ignored prefix (``__MACOSX/``) and directories are skipped; any other member with another extension is
    skipped and counted (never extracted). Unsafe names and symbolic links refuse before anything is written. Returns
    the skipped-member count per archive."""
    skipped = {}
    for key, ext in ARCHIVES.items():
        src = paths["raw"] / hcfg["raw"][key]["name"]
        dest = guard.new(paths["extracted"] / key)
        with zipfile.ZipFile(src) as z:
            infos = z.infolist()
            for i in infos:
                if _unsafe(i.filename) or (i.external_attr >> 16) & 0o170000 == 0o120000:
                    raise HamStop(f"{src.name}: unsafe member")
            dest.mkdir(parents=True)
            n_skip = 0
            for i in infos:
                name = i.filename
                if i.is_dir() or any(name.startswith(pfx) for pfx in hcfg["ignored_members"]):
                    continue
                if not name.lower().endswith(ext) or Path(name).name.startswith("."):
                    n_skip += 1
                    continue
                target = (dest / name).resolve()
                if dest.resolve() not in target.parents:
                    raise HamStop(f"{src.name}: a member escapes the target folder")
                z.extract(i, dest)
        skipped[key] = n_skip
    return skipped


def index_files(paths: dict[str, Path], hcfg: dict) -> pd.DataFrame:
    """One row per HAM image (sorted ids): the image file from either part (the parts are disjoint) and its mask
    ``<id><mask_suffix>.png``. Refuses a duplicate, a missing or extra mask, a non-ISIC id or another image count."""
    images: dict[str, Path] = {}
    for key in ("images_part_1", "images_part_2"):
        for f in sorted((paths["extracted"] / key).rglob("*")):
            if f.is_file() and f.suffix.lower() == ".jpg":
                if f.stem in images:
                    raise HamStop("an image id appears twice in the image archives")
                images[f.stem] = f
    masks: dict[str, Path] = {}
    sfx = hcfg["mask_suffix"]
    for f in sorted((paths["extracted"] / "masks").rglob("*")):
        if f.is_file() and f.suffix.lower() == ".png":
            if not f.stem.endswith(sfx):
                raise HamStop("a mask file without the mask suffix")
            iid = f.stem[: -len(sfx)]
            if iid in masks:
                raise HamStop("a mask id appears twice")
            masks[iid] = f
    if set(images) != set(masks):
        raise HamStop("the image ids and the mask ids differ")
    ids = sorted(images)
    if any(not AD.IMAGE_ID.fullmatch(i) for i in ids):
        raise HamStop("an image id is not ISIC_<7 digits>")
    if len(ids) != int(hcfg["expected_images"]):
        raise HamStop(f"{len(ids)} images, expected {hcfg['expected_images']}")
    return pd.DataFrame({"image_id": ids, "image_path": [str(images[i]) for i in ids],
                         "mask_path": [str(masks[i]) for i in ids]})


def decode_ham_mask(path: str | Path, shape: tuple[int, int]) -> np.ndarray:
    """(H, W) bool lesion mask: ``adapter.decode_lesion_mask``'s checks (same size as the image, values 0 and 255,
    at least one lesion pixel) for a PNG of mode L, of mode 1 (read as 0/255), or of mode P (palette; PI FINAL
    20261122-0013) ONLY when its grey-converted values are exactly 0 and 255: any other palette is refused by name."""
    try:
        with Image.open(path) as im:
            if im.mode == "1":
                arr = np.asarray(im.convert("L"), dtype=np.uint8)
            elif im.mode == "L":
                arr = np.asarray(im, dtype=np.uint8)
            elif im.mode == "P":
                arr = np.asarray(im.convert("L"), dtype=np.uint8)
                if not np.isin(arr, (0, 255)).all():
                    raise AD.AdapterError(f"{Path(path).name}: palette mask (mode P) with grey values other than 0 "
                                          "and 255")
            else:
                raise AD.AdapterError(f"{Path(path).name}: mask mode {im.mode}, expected L, 1 or a binary P")
    except AD.AdapterError:
        raise
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise AD.AdapterError(f"{Path(path).name}: mask cannot be decoded ({type(exc).__name__})") from exc
    if arr.shape != tuple(shape):
        raise AD.AdapterError(f"{Path(path).name}: mask shape {arr.shape} differs from the image {tuple(shape)}")
    if not np.isin(arr, (0, 255)).all():
        raise AD.AdapterError(f"{Path(path).name}: mask values other than 0 and 255")
    mask = arr == 255
    if not mask.any():
        raise AD.AdapterError(f"{Path(path).name}: empty lesion mask")
    return mask


def process_ham(image_path: str, mask_path: str, size: int) -> dict[str, Any]:
    """The ISIC cache's image and lesion calls (``cache.process_record``) for one HAM image: decode, canvas and
    geometry, lesion coverage, D4 hash, and the centre-point lesion hit from the native mask (A5)."""
    img = AD.decode_rgb(image_path)
    lesion = decode_ham_mask(mask_path, img.shape[:2])
    canvas, geom = AD.to_canvas(img, size)
    r, c = C.centre_pixel(*lesion.shape)
    return {"canvas": canvas, "geometry": geom, "lesion64": C.coverage64(AD.mask_to_canvas(lesion, geom)),
            "dhash": AD.dhash_bits_d4(canvas, geom), "centre_lesion": int(bool(lesion[r, c]))}


def _worker(args):
    iid, ip, mp, size = args
    try:
        return process_ham(ip, mp, size), None
    except AD.AdapterError as exc:
        return None, f"{iid}: {exc}"


def build_cache(cfg: dict, hcfg: dict, hcfg_sha: str, paths: dict[str, Path], guard: WriteGuard, workers: int,
                skipped: dict[str, int], log=None) -> dict[str, Any]:
    """The HAM cache (label-free): every member, then ``HAM_CACHE_RECEIPT.json`` LAST. A record that fails a check
    stops the step with the list of failures (nothing is dropped)."""
    size = int(cfg["imaging"]["canvas"])
    if size != 512 or int(cfg["grouping"]["hash_side"]) != AD.HASH_SIDE:
        raise HamStop("the HAM cache needs the frozen 512 canvas and hash side")
    out = paths["cache"]
    rec_path = guard.new(out / CACHE_RECEIPT)
    for m in CACHE_MEMBERS:
        guard.new(out / m)
    out.mkdir(parents=True, exist_ok=True)
    index = index_files(paths, hcfg)
    n = len(index)
    canvas = np.lib.format.open_memmap(guard.new(out / (CACHE_MEMBERS[1] + ".partial")), mode="w+", dtype=np.uint8,
                                       shape=(n, size, size, 3))
    lesion = np.zeros((n, 64, 64), np.float32)
    hits = np.zeros((n, len(C.CENTRE_COLUMNS)), np.uint8)          # lesion, then the absent patterns (0)
    bits = np.zeros((n, 8, AD.HASH_BITS), bool)
    geoms, failures = [None] * n, []
    jobs = [(index.at[i, "image_id"], index.at[i, "image_path"], index.at[i, "mask_path"], size) for i in range(n)]
    pool = None
    if workers <= 1:
        results = map(_worker, jobs)
    else:
        from multiprocessing import Pool
        pool = Pool(workers)
        results = pool.imap(_worker, jobs, chunksize=8)
    try:
        for i, (res, err) in enumerate(results):
            if err is not None:
                failures.append(err)
                continue
            canvas[i] = res["canvas"]
            lesion[i] = res["lesion64"]
            hits[i, 0] = res["centre_lesion"]
            bits[i] = res["dhash"]
            geoms[i] = res["geometry"]
            if log and (i + 1) % 1000 == 0:
                log.info("ham cache: %d/%d", i + 1, n)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    canvas.flush()
    del canvas
    if failures:
        raise HamStop(f"{len(failures)} HAM record(s) failed: " + "; ".join(failures[:20]))
    ids = index["image_id"].tolist()
    (out / (CACHE_MEMBERS[1] + ".partial")).replace(out / CACHE_MEMBERS[1])
    for name, arr in ((CACHE_MEMBERS[2], lesion), (CACHE_MEMBERS[3], hits), (CACHE_MEMBERS[4], bits)):
        np.save(out / (name + ".partial.npy"), arr)
        (out / (name + ".partial.npy")).replace(out / name)
    index[["image_id"]].to_parquet(out / (CACHE_MEMBERS[0] + ".partial"), index=False)
    (out / (CACHE_MEMBERS[0] + ".partial")).replace(out / CACHE_MEMBERS[0])
    pd.DataFrame(geoms).assign(image_id=ids).to_parquet(out / (CACHE_MEMBERS[5] + ".partial"), index=False)
    (out / (CACHE_MEMBERS[5] + ".partial")).replace(out / CACHE_MEMBERS[5])
    receipt = {"schema": CACHE_SCHEMA, "created_utc": now_utc(), "label_free": True, "n_images": n,
               "ordered_id_sha256": hash_ids(ids), "config_sha256": cfg["_config_sha256"],
               "ham_config_sha256": hcfg_sha, "code_sha256": code_sha256(CODE_FILES),
               "canvas_payload_sha256": array_payload_sha256(np.load(out / CACHE_MEMBERS[1], mmap_mode="r")),
               "members": {m: file_sha256(out / m) for m in CACHE_MEMBERS}, "skipped_members": skipped,
               "centre_point": C.CENTRE_POINT, "label": LABEL}
    atomic_write_json(rec_path, receipt)
    return receipt


def verify_cache(paths: dict[str, Path]) -> dict[str, Any]:
    """Re-hash every HAM cache member named by its receipt (exact member set) and the canvas payload."""
    f = paths["cache"] / CACHE_RECEIPT
    if not f.is_file():
        raise HamStop(f"{CACHE_RECEIPT} is missing: J1 must pass first")
    raw = f.read_bytes()
    rec = json.loads(raw)
    if rec.get("schema") != CACHE_SCHEMA or set(rec.get("members", {})) != set(CACHE_MEMBERS):
        raise HamStop(f"{CACHE_RECEIPT}: wrong schema or member set")
    for m, digest in rec["members"].items():
        if file_sha256(paths["cache"] / m) != digest:
            raise HamStop(f"{m} differs from the HAM cache receipt")
    canvas = np.load(paths["cache"] / CACHE_MEMBERS[1], mmap_mode="r")
    if array_payload_sha256(canvas) != rec["canvas_payload_sha256"]:
        raise HamStop("the HAM canvas payload differs from its receipt")
    ids = pd.read_parquet(paths["cache"] / CACHE_MEMBERS[0])["image_id"].tolist()
    if hash_ids(ids) != rec["ordered_id_sha256"] or len(ids) != rec["n_images"]:
        raise HamStop("the HAM index differs from its receipt")
    return {"receipt_sha256": hashlib.sha256(raw).hexdigest(), "ids": ids, "n": len(ids),
            "npy": paths["cache"] / CACHE_MEMBERS[1]}


# ------------------------------------------------------------------------------------------------ J1: the audit
def isic_hash_arrays(cfg: dict, test_cache_receipt_sha256: str) -> dict[str, dict]:
    """The label-free D4 hash arrays of the three ISIC 2017 splits. Train and validation: through
    ``cache.verify_cache`` (every member re-hashed against its receipt). Test (ruling (i) 151557Z): ONLY
    ``test_dhash_d4.npy`` is read; the test cache receipt is never parsed (it carries label-derived aggregates): its
    file hash must equal ``test_cache_receipt_sha256`` (from the TEST_OPENING_COMPLETED record) and the array's own
    hash is recorded. No ISIC image is decoded and no ISIC label, index or result is read."""
    cache = Path(cfg["paths"]["cache"])
    out = {}
    for split in ("train", "validation"):
        ident = C.verify_cache(cache, split)
        name = f"{split}_dhash_d4.npy"
        out[split] = {"bits": np.load(cache / name), "sha256": ident["members"][name],
                      "cache_receipt_sha256": ident["receipt_sha256"]}
    if file_sha256(cache / C.receipt_name("test")) != test_cache_receipt_sha256:
        raise HamStop("the test cache receipt differs from the one the TEST_OPENING_COMPLETED record binds")
    f = cache / "test_dhash_d4.npy"
    out["test"] = {"bits": np.load(f), "sha256": file_sha256(f), "cache_receipt_sha256": test_cache_receipt_sha256}
    for split, d in out.items():
        b = d["bits"]
        if b.dtype != bool or b.ndim != 3 or b.shape[1:] != (8, AD.HASH_BITS) or not len(b):
            raise HamStop(f"the {split} hash array has another shape or type")
    return out


def audit_links(ham_bits: np.ndarray, isic: dict[str, dict], max_hamming: int, chunk: int) -> np.ndarray:
    """(n, 3) int32: per HAM image the minimum D4 Hamming distance (``adapter.d4_distance``, all 64 orientation
    pairs) to any image of each ISIC split, in ``ISIC_SPLITS`` order. Blocks of ``chunk`` HAM rows bound memory."""
    n = ham_bits.shape[0]
    if ham_bits.dtype != bool or ham_bits.shape[1:] != (8, AD.HASH_BITS):
        raise HamStop("the HAM hash array has another shape or type")
    dmin = np.zeros((n, len(ISIC_SPLITS)), np.int32)
    for k, split in enumerate(ISIC_SPLITS):
        b = isic[split]["bits"]
        for s in range(0, n, chunk):
            dmin[s:s + chunk, k] = AD.d4_distance(ham_bits[s:s + chunk], b).min(axis=1)
    return dmin


def audit_summary(dmin: np.ndarray, max_hamming: int, inputs: dict, code: dict, cfg_sha: str, hcfg_sha: str,
                  ) -> dict[str, Any]:
    """The aggregate audit: links count IMAGES (not pairs); ``links_total`` is the union over the splits, so
    ``n_nonlinked = n_images - links_total``; an image linked to two splits counts once in the total and once in
    each split. No id or per-image value."""
    linked = dmin <= max_hamming
    total = int(linked.any(axis=1).sum())
    return {"schema": AUDIT_SCHEMA, "created_utc": now_utc(), "label": LABEL, "label_free": True, "point": POINT,
            "n_images": int(dmin.shape[0]), "links_total": total,
            "links_by_split": {s: int(linked[:, k].sum()) for k, s in enumerate(ISIC_SPLITS)},
            "n_nonlinked": int(dmin.shape[0] - total), "max_hamming": int(max_hamming), "hash": HASH_WORD,
            "links_count": "images", "inputs_sha256": inputs, "code_sha256": code, "config_sha256": cfg_sha,
            "ham_config_sha256": hcfg_sha}


def nonlinked_mask(paths: dict[str, Path], ids: list[str], max_hamming: int) -> np.ndarray:
    """The non-linked rows (primary set) from the J1 link record, checked against the cache's ordered ids."""
    with np.load(paths["records"] / LINKS) as z:
        if str(z["ordered_id_sha256"]) != hash_ids(ids) or int(z["max_hamming"]) != max_hamming:
            raise HamStop("the link record does not belong to this HAM cache or threshold")
        dmin = z["dmin"]
    return ~(dmin <= max_hamming).any(axis=1)


# ------------------------------------------------------------------------------------------------ J2: labels
def read_labels(paths: dict[str, Path], hcfg: dict, ids: list[str], audit_summary_sha256: str,
                ) -> tuple[np.ndarray, np.ndarray]:
    """The ONLY reader of the label file, called by J2 after its admission and STARTED record. Refuses unless the
    audit summary exists and equals ``audit_summary_sha256`` (pinned in the J2 go), the metadata re-hashes to its pin,
    its header is exactly the configured columns, and its image ids equal the cache's ids exactly (no missing,
    duplicate or extra id). Returns Y (n, 2): melanoma = (dx == mel) and the seborrheic keratosis head NaN (not
    evaluated, ruling (ii)), and the lesion_id groups (n,). Nothing per image is written."""
    summ = paths["results"] / AUDIT_SUMMARY
    if not summ.is_file() or file_sha256(summ) != audit_summary_sha256:
        raise HamStop("labels refused: the audit summary is missing or differs from the pinned hash")
    verify_raw(paths, hcfg, ("metadata",))
    rows: dict[str, tuple[str, str]] = {}
    with open(paths["raw"] / hcfg["raw"]["metadata"]["name"], newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        if header != list(hcfg["metadata_columns"]):
            raise HamStop("the metadata header differs from the configured columns")
        ci, cl, cd = header.index("image_id"), header.index("lesion_id"), header.index("dx")
        for r in reader:
            if len(r) != len(header):
                raise HamStop("a metadata row has another column count")
            if r[ci] in rows:
                raise HamStop("an image id appears twice in the metadata")
            rows[r[ci]] = (r[cl], r[cd])
    if set(rows) != set(ids):
        raise HamStop("the metadata image ids differ from the cache's ids")
    Y = np.full((len(ids), len(AD.HEADS)), np.nan)
    Y[:, 0] = [float(rows[i][1] == hcfg["melanoma_dx"]) for i in ids]
    groups = np.array([rows[i][0] for i in ids], dtype=str)
    if any(not g for g in groups):
        raise HamStop("an empty lesion_id")
    return Y, groups


# ------------------------------------------------------------------------------------------------ J2: estimates
def ne_block(reason: str) -> dict:
    """The NE form the results pipeline resolves (ledger: an object with "status": "NE")."""
    return {"status": "NE", "reason": reason}


def subset_estimates(L: np.ndarray, gradcam: np.ndarray, grid: np.ndarray | None, Y: np.ndarray, groups: np.ndarray,
                     lesion64: np.ndarray, centre_hits: np.ndarray, rows: np.ndarray, bs, st: dict,
                     temps: dict, t_model: float) -> dict:
    """One cell on one subset: every entry ``analysis.classification`` returns for the ``full`` variant (calibrated
    with its frozen validation temperatures; the frozen threshold), and every entry ``analysis.localisation``
    returns for the Grad-CAM map and, in grid cells, the exact grid map. Patterns are absent (zero coverage, present
    0), so their regions are NE; the bootstrap ``bs`` is the lesion_id-clustered one of these rows."""
    n_r = int(rows.sum())
    if not n_r:
        return {**ne_block(NE_EMPTY), "n_images": 0}
    P = AN.calibrated(L[rows], temps)
    cls = AN.classification(P, Y[rows], np.full(n_r, float(t_model)), bs, st)
    pat = np.zeros((n_r, len(AD.PATTERNS), 64, 64), np.float32)
    pres = np.zeros((n_r, len(AD.PATTERNS)), np.uint8)
    les, cen = lesion64[rows], centre_hits[rows]
    loc = {"model": MODEL_WORD, "gradcam": AN.localisation(gradcam[rows], les, pat, pres, bs, cen),
           "exact_grid": (ne_block(NE_GAP_EXACT) if grid is None
                          else AN.localisation(grid[rows], les, pat, pres, bs, cen))}
    return {"n_images": n_r, "n_mel": int(np.nansum(Y[rows, 0])), "n_lesions": len(set(groups[rows].tolist())),
            "classification": {"full": cls}, "localisation": loc}


def bootstraps(groups: np.ndarray, masks: dict[str, np.ndarray], st: dict) -> dict:
    """One lesion_id-clustered group bootstrap per subset (``analysis.bootstrap``: frozen replicate count and seed),
    shared by the four cells so that cell contrasts would be paired."""
    return {s: AN.bootstrap(groups[m], st) if m.any() else None for s, m in masks.items()}


def results_doc(cells: dict, masks: dict, st: dict, ident: dict) -> dict:
    return {"schema": RESULTS_SCHEMA, "created_utc": now_utc(), "label": LABEL, "point": POINT, "seed": 1,
            "variant": "full", "primary_subset": "non_linked", "sensitivity_subset": "full",
            "subset_n_images": {s: int(m.sum()) for s, m in masks.items()},
            "bootstrap": {"unit": "lesion_id", "n_boot": int(st["n_boot"]), "seed": int(st["boot_seed"])},
            "cells": cells, "sk_head": ne_block(NE_SK), "pattern_endpoints": ne_block(NE_PATTERN),
            "rules": ne_block(NE_RULES), **ident}


# ------------------------------------------------------------------------------------------------ C4: words-only check
_DIGITS = re.compile(r"\d+")
_SHA = re.compile(r"[0-9a-f]{64}")
_UTC = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ")
COUNT_KEYS = frozenset({"n_images", "n_mel", "n_lesions", "n_rows", "n_positive", "n_maps", "n_nonlinked"})


def key_paths(obj: Any, prefix: str = "") -> set[str]:
    """Every key path of a JSON document, '/'-joined, list items as '[]', digit runs masked as '#'."""
    out = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{prefix}/{_DIGITS.sub('#', str(k))}"
            out.add(p)
            out |= key_paths(v, p)
    elif isinstance(obj, list):
        for v in obj:
            out |= key_paths(v, prefix + "[]")
    return out


def _walk(obj: Any, key: str = "", parent: str = ""):
    """(parent key, key, value) of every leaf and list."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _walk(v, str(k), key)
    elif isinstance(obj, list):
        yield parent, key, obj
        for v in obj:
            yield from _walk(v, key, parent)
    else:
        yield parent, key, obj


def words_check(doc: dict, expected_keys: frozenset, allowed_strings: frozenset) -> dict[str, bool]:
    """C4 (post-run, words only): the exact key set; no list longer than a CI pair; every string an allowed word, a
    SHA-256 or a UTC stamp; every count 0 or >= 2 (n_ge_2: the ``COUNT_KEYS``, ``links_total`` and each
    ``links_by_split`` value, addendum 1 LOW-1). Returns the four verdicts, never a value."""
    keys_ok = key_paths(doc) == set(expected_keys)
    lists_ok = strings_ok = n_ok = True
    for parent, key, v in _walk(doc):
        if isinstance(v, list):
            lists_ok &= len(v) <= 2
        elif isinstance(v, str):
            strings_ok &= v in allowed_strings or bool(_SHA.fullmatch(v)) or bool(_UTC.fullmatch(v))
        elif (key in COUNT_KEYS or key == "links_total" or parent == "links_by_split") and not isinstance(v, bool):
            n_ok &= isinstance(v, int) and (v == 0 or v >= 2)
    return {"keys": keys_ok, "lists": lists_ok, "strings": strings_ok, "n_ge_2": n_ok}
