"""Cache step library of the ISIC study (the ISIC counterpart of pilot steps s01/s02; no pilot import).

For one official split it builds, from the extracted challenge files: the index (labels, near-duplicate groups and,
for TRAIN only, the folds), the 512-pixel RGB canvases (uint8), the lesion and pattern coverage maps on a 64 x 64
grid (exact 8 x 8 block means of the 512-pixel coverage), the A5 centre-point hits (``<split>_centre_hits.npy``,
below), the targets B, the canvas geometry and the QC counts, and a receipt listing every member's SHA-256 plus
aggregate counts. Every fit verifies that receipt before reading anything.

A5 centre point (review R-M3): membership of the image's centre point in the FULL-RESOLUTION masks, computed here,
during the authorized cache construction, from the native lesion mask and the native pattern regions R_p (pattern
AND lesion, the regions of B and of the coverage maps); never from the coverage grid. Convention (``CENTRE_POINT``):
native image coordinates, pixel (r, c) is the half-open square [c, c + 1) x [r, r + 1); the centre point is
(x, y) = (W / 2, H / 2); it lies in pixel (row H // 2, col W // 2). For an odd side the point is that pixel's own
centre (the exact middle pixel); for an even side it is the corner shared by the four middle pixels and the
half-open rule assigns it to the lower-right one (index side / 2), the same rule as the half-open grid cells used
elsewhere. Native coordinates are used because the masks are exact there (the canvas coverage is resampled and
fractional, so a point on the canvas has no exact membership); the native centre maps to the canvas content centre
(pad + content / 2) under the canvas resize. One row per image, columns ``CENTRE_COLUMNS`` (lesion, then R_p of
each pattern), uint8 0/1; bound in the receipt like every member and consumed only after the split's seal (train
after its download seal, validation after VALIDATION_PASS STARTED, test after TEST_OPENING STARTED).

VALIDATION admission witness (review N-H1): the validation receipt carries label-derived aggregates, so the cache
step also publishes ``CACHE_ADMISSION_validation.json``, LABEL-FREE: schema, config and code identities, the source
identities (train cache receipt, label-free validation audit, validation images, ordered ids, image count), the
24-fit admission summary and the SHA-256 of the protected receipt. It is built from values held in memory before the
receipt is written, never by reading a label-bearing file; the validation pass reads only this witness before its
STARTED record and re-hashes the receipt after it.

Partition rule (design plan 3, 10): TRAIN may be cached at any time after the download; VALIDATION only after the
full completion verifier has confirmed all 24 current study fits (``check_partition``; reviews M7, B-M1); TEST is
refused here: it is opened once, by the test-opening step of a later increment, after the freeze receipt.
Exploratory, not pre-registered.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import adapter as AD
from .common import (
    array_payload_sha256,
    atomic_write_json,
    code_sha256,
    file_sha256,
    hash_ids,
    now_utc,
)

RECEIPT_SCHEMA = "isic2017.cache_receipt/2"
WITNESS_SCHEMA = "isic2017.cache_admission_witness/1"
CELLS = ("cnxt_grid", "cnxt_gap", "rn50_grid", "rn50_gap")
FITS = ("0", "1", "2", "3", "4", "full")
CENTRE_COLUMNS = ("lesion", *AD.PATTERNS)
CENTRE_POINT = {"coordinates": "native_image_pixels_half_open", "point": "x_w_over_2_y_h_over_2",
                "pixel": "row_h_floordiv_2_col_w_floordiv_2", "odd_side": "the_middle_pixel",
                "even_side": "lower_right_of_the_four_middle_pixels", "masks": "full_resolution_lesion_and_r_p",
                "columns": list(CENTRE_COLUMNS), "dtype": "uint8_0_1"}


def member_names(split: str) -> list[str]:
    return [f"{split}_index.parquet", f"{split}_canvas_512.npy", f"{split}_lesion_cov64.npy",
            f"{split}_pattern_cov64.npy", f"{split}_B.parquet", f"{split}_geometry.parquet", f"{split}_qc.parquet",
            f"{split}_dhash_d4.npy", f"{split}_centre_hits.npy"]


def receipt_name(split: str) -> str:
    return f"CACHE_RECEIPT_{split}.json"


def witness_name(split: str) -> str:
    """The label-free admission witness of a split's cache (validation only; review N-H1)."""
    return f"CACHE_ADMISSION_{split}.json"


def centre_pixel(h: int, w: int) -> tuple[int, int]:
    """(row, col) of the native pixel holding the image centre point (W / 2, H / 2) under half-open pixels."""
    if h < 1 or w < 1:
        raise AD.AdapterError("centre_pixel needs a non-empty image")
    return h // 2, w // 2


def centre_hits(lesion: np.ndarray, patterns: dict[str, np.ndarray]) -> np.ndarray:
    """(5,) uint8: is the centre pixel in the native lesion mask, then in each native R_p = pattern AND lesion."""
    r, c = centre_pixel(*lesion.shape)
    les = bool(lesion[r, c])
    return np.array([les, *(les and bool(patterns[p][r, c]) for p in AD.PATTERNS)], dtype=np.uint8)


def process_record(row, size: int, pf: float) -> dict[str, Any]:
    """``adapter.process_record`` (the same calls in the same order, one decode of each file) plus the A5 centre-point
    hits from the same native masks (``centre_hits``)."""
    img = AD.decode_rgb(row["image_path"])
    hw = img.shape[:2]
    lesion = AD.decode_lesion_mask(row["mask_path"], hw)
    pats = AD.pattern_masks(AD.decode_superpixels(row["superpixels_path"], hw), AD.read_features(row["features_path"]))
    canvas, geom = AD.to_canvas(img, size)
    targets, qc = AD.semantic_targets(lesion, pats, geom, pf)
    return {"image_id": row["image_id"], "canvas": canvas, "geometry": geom,
            "lesion_canvas": AD.mask_to_canvas(lesion, geom),
            "pattern_canvas": np.stack([AD.mask_to_canvas(pats[p] & lesion, geom) for p in AD.PATTERNS]),
            "targets": targets, "qc": qc, "dhash": AD.dhash_bits_d4(canvas, geom),
            "centre_hits": centre_hits(lesion, pats)}


def resolve_dir(folder: str | Path) -> Path:
    """An extracted archive folder, descending once into its single top-level directory if it has one and no files."""
    p = Path(folder)
    entries = list(p.iterdir())
    dirs = [e for e in entries if e.is_dir()]
    if len(dirs) == 1 and len(dirs) == len(entries):
        return dirs[0]
    return p


def split_inputs(extracted_root: str | Path, split: str) -> dict[str, Path]:
    """The adapter's four inputs under ``<extracted_root>/<split>/{data,part1,part2,part3.csv}``."""
    r = Path(extracted_root) / split
    return {"images_dir": resolve_dir(r / "data"), "part1_dir": resolve_dir(r / "part1"),
            "part2_dir": resolve_dir(r / "part2"), "part3_csv": r / "part3.csv"}


ADMISSION_BY = "steps/fit.verify_study_complete"


def check_partition(split: str, artifacts: str | Path, completion: Callable[[], dict] | None = None) -> dict | None:
    """Admission of a split, called BEFORE any of its files is listed (reviews M7 and B-M1).

    TRAIN: always admitted. VALIDATION: only through ``completion``, the full completion verifier of the 24 current
    study fits (``steps/fit.verify_study_complete``: expected identity, exact member set and re-hashed members of
    every fit; smoke receipts, placeholders, stale recipes and missing or changed outputs are refused). Its summary
    is returned and bound into the validation cache receipt. TEST: always refused (opened once, later, after the
    freeze receipt)."""
    if split == "train":
        return None
    if split == "validation":
        if completion is None:
            raise AD.AdapterError("the validation split needs the completion verifier of the 24 study fits")
        try:
            summary = completion()
        except AD.AdapterError:
            raise
        except (RuntimeError, OSError, ValueError, KeyError) as exc:
            raise AD.AdapterError(f"validation refused: the study fits do not verify ({exc})") from None
        if not (isinstance(summary, dict) and summary.get("verified_by") == ADMISSION_BY
                and len(summary.get("fits", {})) == len(CELLS) * len(FITS)):
            raise AD.AdapterError("validation refused: the completion verifier did not confirm all 24 fits")
        return summary
    raise AD.AdapterError(f"split {split!r} is not opened by the cache step")


def _worker(args):
    row, size, pf = args
    try:
        return process_record(row, size, pf), None
    except AD.AdapterError as exc:
        return None, f"{row['image_id']}: {exc}"


def coverage64(cov: np.ndarray) -> np.ndarray:
    """(..., 512, 512) coverage -> (..., 64, 64) exact 8 x 8 block means."""
    s = cov.shape
    if s[-1] != 512 or s[-2] != 512:
        raise AD.AdapterError("coverage64 needs a 512-pixel coverage map")
    return cov.reshape(*s[:-2], 64, 8, 64, 8).mean(axis=(-3, -1)).astype(np.float32)


def build_cache(cfg: dict, split: str, inputs: dict[str, Path], out_dir: str | Path, workers: int,
                artifacts: str | Path, code: dict[str, str], log=None, admission: dict | None = None) -> dict[str, Any]:
    """Build every member for ``split`` into ``out_dir`` and publish the receipt LAST. Any record that fails a check
    stops the step with the list of failures (aggregate messages; nothing is dropped). VALIDATION needs the
    ``admission`` summary that ``check_partition`` returned (the caller ran it before listing any file); TEST is
    refused."""
    if split == "test":
        check_partition(split, artifacts)
    if split == "validation" and not (isinstance(admission, dict) and admission.get("verified_by") == ADMISSION_BY):
        raise AD.AdapterError("the validation cache needs the admission of check_partition (24 verified fits)")
    size = int(cfg["imaging"]["canvas"])
    if size != 512:
        raise AD.AdapterError("the grid bottleneck needs the 512-pixel canvas")
    pf = float(cfg["targets"]["periphery_fraction"])
    gcfg = cfg["grouping"]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rec_path = out / receipt_name(split)
    if rec_path.exists():
        raise AD.AdapterError(f"{rec_path.name} exists; a cache is never rebuilt in place")
    index = AD.build_split_index(split, **inputs)
    n = len(index)
    expected = cfg["data"]["expected_images"].get(split)
    names = member_names(split)
    canvas = np.lib.format.open_memmap(out / (names[1] + ".partial"), mode="w+", dtype=np.uint8, shape=(n, size, size, 3))
    lesion = np.zeros((n, 64, 64), np.float32)
    pattern = np.zeros((n, len(AD.PATTERNS), 64, 64), np.float32)
    if int(gcfg["hash_side"]) != AD.HASH_SIDE:
        raise AD.AdapterError("grouping.hash_side must equal the adapter's hash side")
    bits = np.zeros((n, 8, AD.HASH_BITS), bool)
    hits = np.zeros((n, len(CENTRE_COLUMNS)), np.uint8)
    B, G, Q, failures = [None] * n, [None] * n, [None] * n, []
    rows = [{k: index.at[i, k] for k in ("image_id", "image_path", "superpixels_path", "mask_path", "features_path")}
            for i in range(n)]
    jobs = [(r, size, pf) for r in rows]
    results = map(_worker, jobs) if workers <= 1 else None
    pool = None
    if results is None:
        from multiprocessing import Pool
        pool = Pool(workers)
        results = pool.imap(_worker, jobs, chunksize=4)
    try:
        for i, (res, err) in enumerate(results):
            if err is not None:
                failures.append(err)
                continue
            canvas[i] = res["canvas"]
            lesion[i] = coverage64(res["lesion_canvas"])
            pattern[i] = coverage64(res["pattern_canvas"])
            bits[i] = res["dhash"]
            hits[i] = res["centre_hits"]
            B[i], G[i], Q[i] = res["targets"], res["geometry"], res["qc"]
            if log and (i + 1) % 250 == 0:
                log.info("cache %s: %d/%d", split, i + 1, n)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    canvas.flush()
    del canvas
    if failures:
        raise AD.AdapterError(f"{len(failures)} record(s) failed: " + "; ".join(failures[:20]))
    groups = AD.group_ids(index["image_id"].tolist(), bits, int(gcfg["max_hamming"]), int(gcfg["max_group_size"]))
    idx = index[["image_id", "split", "diagnosis", *AD.HEADS]].assign(group_id=groups)
    support = None
    if split == "train":
        idx = AD.assign_folds(idx, cfg["folds"])
        support = AD.check_fold_support(idx, cfg["folds"]["support_minimum_melanoma"], int(cfg["folds"]["n_outer"]))
    ids = idx["image_id"].tolist()
    if ids != index["image_id"].tolist():
        raise AD.AdapterError("the index order changed while building the cache")

    def parquet(name: str, df: pd.DataFrame) -> None:
        tmp = out / (name + ".partial")
        df.to_parquet(tmp, index=False)
        tmp.replace(out / name)

    Path(out / (names[1] + ".partial")).replace(out / names[1])
    np.save(out / (names[2] + ".partial.npy"), lesion)
    Path(out / (names[2] + ".partial.npy")).replace(out / names[2])
    np.save(out / (names[3] + ".partial.npy"), pattern)
    Path(out / (names[3] + ".partial.npy")).replace(out / names[3])
    np.save(out / (names[7] + ".partial.npy"), bits)
    Path(out / (names[7] + ".partial.npy")).replace(out / names[7])
    np.save(out / (names[8] + ".partial.npy"), hits)
    Path(out / (names[8] + ".partial.npy")).replace(out / names[8])
    parquet(names[0], idx)
    parquet(names[4], pd.DataFrame(B).assign(image_id=ids)[["image_id", *AD.target_names()]])
    parquet(names[5], pd.DataFrame(G).assign(image_id=ids))
    parquet(names[6], pd.DataFrame(Q).assign(image_id=ids))
    sizes = Counter(Counter(groups).values())
    Bdf = pd.DataFrame(B)
    aggregates = {
        "n_images": n, "expected_images": expected, "matches_expected": expected is None or n == expected,
        "diagnosis_counts": idx["diagnosis"].value_counts().sort_index().to_dict(),
        "n_groups": len(set(groups)), "group_size_histogram": {str(k): v for k, v in sorted(sizes.items())},
        "pattern_present_counts": {p: int(Bdf[f"{p}_present"].sum()) for p in AD.PATTERNS},
        "pattern_px_outside_lesion_total": {p: int(pd.DataFrame(Q)[f"{p}_px_outside_lesion"].sum())
                                            for p in AD.PATTERNS},
        "mean_pad_fraction": float(pd.DataFrame(G)["pad_fraction"].mean()),
        "ignored_files": index.attrs.get("ignored_files", {}),
        "groups_with_conflicting_diagnoses": int((idx.groupby("group_id")["diagnosis"].nunique() > 1).sum()),
    }
    if split == "validation":
        aggregates["validation_admission"] = admission
    if split == "train":
        aggregates["fold_melanoma_support"] = support
        aggregates["fold_role_counts"] = {
            f"f{f}": idx[f"role_f{f}"].value_counts().sort_index().to_dict() for f in range(int(cfg["folds"]["n_outer"]))}
    receipt = {"schema": RECEIPT_SCHEMA, "split": split, "created_utc": now_utc(), "run_id": cfg["run_id"],
               "config_sha256": cfg["_config_sha256"], "code_sha256": code, "ordered_id_sha256": hash_ids(ids),
               "canvas_payload_sha256": array_payload_sha256(np.load(out / names[1], mmap_mode="r")),
               "members": {m: file_sha256(out / m) for m in names}, "centre_point": CENTRE_POINT,
               "aggregates": aggregates, "label": "exploratory, not pre-registered"}
    atomic_write_json(rec_path, receipt)
    if split == "validation":
        write_witness(cfg, out, receipt, file_sha256(rec_path))
    return receipt


def write_witness(cfg: dict, cache: Path, receipt: dict, receipt_sha256: str) -> dict:
    """N-H1: the LABEL-FREE admission witness of the validation cache, from label-free values only (the receipt dict
    held in memory, whose label-derived ``aggregates`` other than the 24-fit admission summary are NOT copied; the
    receipt file is only hashed as bytes). Written once, after the receipt."""
    path = cache / witness_name("validation")
    if path.exists():
        raise AD.AdapterError(f"{path.name} exists; a cache is never rebuilt in place")
    train_ident = verify_cache(cache, "train")
    audit = verify_audit(cfg, cache, train_ident)
    wit = {"schema": WITNESS_SCHEMA, "split": "validation", "label_free": True, "created_utc": now_utc(),
           "run_id": receipt["run_id"], "config_sha256": receipt["config_sha256"], "code_sha256": receipt["code_sha256"],
           "receipt_schema": receipt["schema"], "train_cache_receipt_sha256": train_ident["receipt_sha256"],
           "validation_audit_sha256": audit["audit_sha256"],
           "validation_images_sha256": audit["validation_images_sha256"],
           "ordered_id_sha256": receipt["ordered_id_sha256"], "n_images": receipt["aggregates"]["n_images"],
           "centre_point": receipt["centre_point"],
           "validation_admission": receipt["aggregates"]["validation_admission"],
           "protected_receipt": {"name": receipt_name("validation"), "sha256": receipt_sha256},
           "label": "exploratory, not pre-registered"}
    atomic_write_json(path, wit)
    return wit


def verify_cache(cache_dir: str | Path, split: str) -> dict[str, Any]:
    """Re-hash every member named by the split's receipt (and the canvas payload); returns the identity bound into
    each fit, or raises. Only a receipt with exactly the expected member set is accepted."""
    d = Path(cache_dir)
    f = d / receipt_name(split)
    if not f.is_file():
        raise AD.AdapterError(f"{f.name} is missing: the cache step must pass first")
    raw = f.read_bytes()
    rec = json.loads(raw)
    if rec.get("schema") != RECEIPT_SCHEMA or rec.get("split") != split:
        raise AD.AdapterError(f"{f.name}: wrong schema or split")
    if set(rec.get("members", {})) != set(member_names(split)):
        raise AD.AdapterError(f"{f.name}: unexpected member set")
    if rec.get("centre_point") != CENTRE_POINT:
        raise AD.AdapterError(f"{f.name}: another centre-point convention (A5)")
    for m, digest in rec["members"].items():
        if not (d / m).is_file() or file_sha256(d / m) != digest:
            raise AD.AdapterError(f"{m} differs from the cache receipt")
    if array_payload_sha256(np.load(d / f"{split}_canvas_512.npy", mmap_mode="r")) != rec["canvas_payload_sha256"]:
        raise AD.AdapterError("canvas payload differs from the cache receipt")
    return {"receipt_sha256": hashlib.sha256(raw).hexdigest(), "members": rec["members"],
            "ordered_id_sha256": rec["ordered_id_sha256"]}


AUDIT_SCHEMA = "isic2017.cross_split_audit/2"
AUDIT_NAME = "CROSS_SPLIT_AUDIT_validation.json"
AUDIT_PAIRS = "cross_split_links_validation.parquet"
AUDIT_CODE_FILES = ["isic/steps/audit_validation.py", "isic/isic2017/cache.py", "isic/isic2017/adapter.py"]


def audit_binding(cfg: dict) -> dict[str, Any]:
    """What the audit result depends on besides its inputs: the grouping settings, the canvas size and the code."""
    g = json.dumps({"grouping": cfg["grouping"], "canvas": cfg["imaging"]["canvas"]}, sort_keys=True)
    return {"grouping_sha256": hashlib.sha256(g.encode("utf-8")).hexdigest(),
            "code_sha256": code_sha256(AUDIT_CODE_FILES)}


def verify_audit(cfg: dict, cache_dir: str | Path, train_ident: dict) -> dict[str, Any]:
    """Fit admission (review B-M3): the label-free train-validation audit must exist, verify and be bound to the
    CURRENT train cache receipt, grouping settings and audit code; a missing, stale or altered audit refuses the
    fit (smoke and study) before any training. Returns the identity bound into every fit."""
    cache = Path(cache_dir)
    f = cache / AUDIT_NAME
    if not f.is_file():
        raise AD.AdapterError(f"{AUDIT_NAME} is missing: run the label-free validation audit before any fit")
    raw = f.read_bytes()
    try:
        rec = json.loads(raw)
    except ValueError:
        raise AD.AdapterError(f"{AUDIT_NAME} is not valid JSON") from None
    want = {"schema": AUDIT_SCHEMA, "label_free": True, "train_cache_receipt_sha256": train_ident["receipt_sha256"],
            **audit_binding(cfg)}
    bad = sorted(k for k, v in want.items() if rec.get(k) != v)
    if bad:
        raise AD.AdapterError(f"{AUDIT_NAME} does not match the current inputs ({', '.join(bad)}); a new audit is needed")
    pairs = cache / AUDIT_PAIRS
    if not pairs.is_file() or file_sha256(pairs) != rec.get("pairs_file_sha256"):
        raise AD.AdapterError(f"{AUDIT_PAIRS} differs from the audit receipt")
    return {"audit_sha256": hashlib.sha256(raw).hexdigest(),
            "validation_images_sha256": rec["validation_images_sha256"]}


def _audit_worker(path: str) -> tuple[np.ndarray | None, str | None]:
    try:
        canvas, geom = AD.to_canvas(AD.decode_rgb(path), 512)
        return AD.dhash_bits_d4(canvas, geom), None
    except AD.AdapterError as exc:
        return None, str(exc)


def audit_validation_links(cfg: dict, extracted_root: str | Path, cache_dir: str | Path, workers: int = 1,
                           ) -> dict[str, Any]:
    """Label-free train-validation duplicate audit, run BEFORE the fits (design plan 4, 10 stage 4): only the
    validation IMAGES are listed and decoded (no superpixel map, Part 1, Part 2 or Part 3 file is opened); their D4
    hashes are compared with the verified train hashes. Writes the aggregate ``CROSS_SPLIT_AUDIT_validation.json``
    and, for the cluster only, the linked pairs ``cross_split_links_validation.parquet``. Refuses to run twice.
    The receipt binds the train cache receipt, the grouping settings, the audit code and the validation images
    (ordered ids and per-image file SHA-256, folded into one hash); every fit verifies it (``verify_audit``)."""
    cache = Path(cache_dir)
    out = cache / AUDIT_NAME
    if out.exists():
        raise AD.AdapterError(f"{out.name} exists; the audit runs once")
    train_ident = verify_cache(cache, "train")
    train_ids = pd.read_parquet(cache / "train_index.parquet")["image_id"].tolist()
    train_bits = np.load(cache / "train_dhash_d4.npy")
    images, _ = AD._scan(resolve_dir(Path(extracted_root) / "validation" / "data"), "image")
    ids = sorted(images)
    paths = [str(images[i]) for i in ids]
    image_lines = "".join(f"{i}\t{file_sha256(images[i])}\n" for i in ids)
    if workers <= 1:
        res = [_audit_worker(x) for x in paths]
    else:
        from multiprocessing import Pool
        with Pool(workers) as pool:
            res = pool.map(_audit_worker, paths, chunksize=4)
    errors = [e for _, e in res if e is not None]
    if errors:
        raise AD.AdapterError(f"{len(errors)} validation image(s) failed: " + "; ".join(errors[:20]))
    bits = np.stack([b for b, _ in res])
    thr = int(cfg["grouping"]["max_hamming"])
    links = AD.cross_split_links(train_ids, train_bits, ids, bits, thr)
    pairs = pd.DataFrame(links, columns=["train_image_id", "validation_image_id", "d4_distance"])
    tmp = cache / (AUDIT_PAIRS + ".partial")
    pairs.to_parquet(tmp, index=False)
    tmp.replace(cache / AUDIT_PAIRS)
    rec = {"schema": AUDIT_SCHEMA, "created_utc": now_utc(), "split": "validation", "label_free": True,
           "train_cache_receipt_sha256": train_ident["receipt_sha256"], **audit_binding(cfg),
           "validation_ordered_id_sha256": hash_ids(ids),
           "validation_images_sha256": hashlib.sha256(image_lines.encode("utf-8")).hexdigest(),
           "max_hamming": thr, "n_validation_images": len(ids), "n_pairs": len(links),
           "n_linked_validation_images": int(pairs["validation_image_id"].nunique()),
           "n_linked_train_images": int(pairs["train_image_id"].nunique()),
           "distance_histogram": {str(k): int(v) for k, v in pairs["d4_distance"].value_counts().sort_index().items()},
           "pairs_file_sha256": file_sha256(cache / AUDIT_PAIRS),
           "policy": cfg["grouping"]["cross_split_audit"]["policy"], "label": "exploratory, not pre-registered"}
    atomic_write_json(out, rec)
    return rec
