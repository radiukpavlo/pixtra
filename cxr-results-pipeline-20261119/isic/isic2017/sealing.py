"""Opening records, the freeze receipt and the guarded test cache of the ISIC study (design plan 10 stages 7-9, A.9;
config block ``sealing``).

* **Opening records.** ``<artifacts>/sealing/<NAME>_STARTED.json`` is written atomically AND exclusively (a hard link
  of a fsynced temporary file; never replaced) before the first protected file access; ``<NAME>_COMPLETED.json`` at
  the end. Any existing STARTED record refuses a new run: with COMPLETED the opening already happened (opened once);
  without it the study STOPS, and a rerun needs a written integrator decision with a deviation row. The absence of a
  COMPLETED record never implies retry permission. Names: ``VALIDATION_PASS`` and ``TEST_OPENING``.
* **Freeze receipt** ``<artifacts>/frozen/FREEZE_RECEIPT.json``: the body carries its own canonical SHA-256 and binds
  every frozen file by SHA-256; the validation pass's COMPLETED record binds the receipt file's SHA-256. ``verify_freeze``
  re-checks all of it plus the current config and code against the frozen ones, touching no test file.
* **Guarded test cache** (``build_test_cache``): the cache step library refuses TEST (``cache.check_partition``);
  this separate path builds the test cache only inside the test-opening job, after ``check_test_opening`` has
  verified the TEST_OPENING STARTED record and the freeze receipt it names. It reuses the cache library's record
  worker (with the A5 centre-point hits from the full-resolution masks, review R-M3) and receipt format, so
  ``cache.verify_cache(cache, "test")`` verifies it.

Exploratory, not pre-registered.
"""
from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import adapter as AD
from . import cache as C
from .analysis import canonical_json, sha256_bytes
from .common import (
    _fsync_dir,
    array_payload_sha256,
    atomic_write_json,
    code_sha256,
    file_sha256,
    hash_ids,
    now_utc,
)

OPENING_SCHEMA = "isic2017.opening_record/1"
FREEZE_SCHEMA = "isic2017.freeze_receipt/1"
VALIDATION_PASS, TEST_OPENING = "VALIDATION_PASS", "TEST_OPENING"
FREEZE_NAME = "FREEZE_RECEIPT.json"
LABEL = "exploratory, not pre-registered"


class SealStop(RuntimeError):
    """A sealing rule refuses the run (design plan 10): nothing protected has been opened by the refusing call."""


def seal_dir(cfg: dict) -> Path:
    return Path(cfg["paths"]["artifacts"]) / "sealing"


def frozen_dir(cfg: dict) -> Path:
    return Path(cfg["paths"]["artifacts"]) / "frozen"


def records(cfg: dict, name: str) -> tuple[Path, Path]:
    if name not in (VALIDATION_PASS, TEST_OPENING):
        raise ValueError(name)
    d = seal_dir(cfg)
    return d / f"{name}_STARTED.json", d / f"{name}_COMPLETED.json"


def refuse_if_started(cfg: dict, name: str) -> None:
    started, completed = records(cfg, name)
    if completed.exists():
        raise SealStop(f"{name}: already COMPLETED; it runs once (design plan 10, 12: no second opening)")
    if started.exists():
        raise SealStop(f"{name}: a STARTED record exists without COMPLETED: STOP. A rerun needs a written integrator "
                       "decision with a deviation row; a missing completion record never implies retry permission")


def exclusive_write_json(path: Path, obj: dict) -> str:
    """Atomic AND exclusive: the fsynced temporary file is hard-linked to ``path`` (fails if it exists), so a record is
    complete when visible and is never replaced. Returns the SHA-256 of the written bytes."""
    return exclusive_write_bytes(path, canonical_json(obj) + b"\n")


def exclusive_write_bytes(path: Path, data: bytes) -> str:
    """``exclusive_write_json`` for given bytes (e.g. a copied record)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    try:
        os.link(tmp, path)
    except FileExistsError:
        raise SealStop(f"{path.name} exists; records are never replaced") from None
    finally:
        tmp.unlink(missing_ok=True)
    _fsync_dir(path.parent)
    return sha256_bytes(data)


def write_started(cfg: dict, name: str, body: dict) -> tuple[Path, str]:
    refuse_if_started(cfg, name)
    started, _ = records(cfg, name)
    rec = {"schema": OPENING_SCHEMA, "record": "STARTED", "name": name, "utc": now_utc(), **body, "label": LABEL}
    return started, exclusive_write_json(started, rec)


def write_completed(cfg: dict, name: str, body: dict) -> tuple[Path, str]:
    started, completed = records(cfg, name)
    if not started.exists():
        raise SealStop(f"{name}: COMPLETED without a STARTED record")
    rec = {"schema": OPENING_SCHEMA, "record": "COMPLETED", "name": name, "utc": now_utc(),
           "started_sha256": file_sha256(started), **body, "label": LABEL}
    return completed, exclusive_write_json(completed, rec)


# ------------------------------------------------------------------------------------------------ freeze receipt
def body_sha256(body: dict) -> str:
    return sha256_bytes(canonical_json({k: v for k, v in body.items() if k != "body_sha256"}))


def write_freeze_receipt(cfg: dict, body: dict) -> tuple[Path, str]:
    body = {"schema": FREEZE_SCHEMA, **body, "label": LABEL}
    body["body_sha256"] = body_sha256(body)
    path = frozen_dir(cfg) / FREEZE_NAME
    return path, exclusive_write_json(path, body)


def verify_freeze(cfg: dict, code_files: list[str]) -> dict:
    """The test-opening admission, metadata only: the validation pass COMPLETED record exists and binds the freeze
    receipt's SHA-256; the receipt's self hash, schema, config SHA-256 (the current config), code SHA-256 (the current
    code of ``code_files``) and every bound file (frozen payloads, the 24 checkpoints) verify. Raises SealStop."""
    _, completed = records(cfg, VALIDATION_PASS)
    if not completed.is_file():
        raise SealStop("no VALIDATION_PASS_COMPLETED record: the freeze receipt does not exist yet")
    comp = json.loads(completed.read_bytes())
    path = frozen_dir(cfg) / FREEZE_NAME
    if not path.is_file():
        raise SealStop("the freeze receipt is missing")
    raw = path.read_bytes()
    sha = sha256_bytes(raw)
    if comp.get("freeze_receipt_sha256") != sha:
        raise SealStop("the freeze receipt differs from the one the validation pass completed with")
    try:
        body = json.loads(raw)
    except ValueError:
        raise SealStop("the freeze receipt is not valid JSON") from None
    if body.get("schema") != FREEZE_SCHEMA or body.get("body_sha256") != body_sha256(body):
        raise SealStop("the freeze receipt fails its own hash")
    if body.get("config_sha256") != cfg["_config_sha256"]:
        raise SealStop("the current config differs from the frozen config")
    if sorted(body.get("code_sha256", {})) != sorted(code_files) or body["code_sha256"] != code_sha256(code_files):
        raise SealStop("the current code differs from the frozen code")
    for f, digest in body.get("bound_files", {}).items():
        if not Path(f).is_file() or file_sha256(f) != digest:
            raise SealStop(f"a frozen file differs from the freeze receipt: {Path(f).name}")
    return {"freeze_receipt_sha256": sha, "body": body, "path": str(path)}


# ------------------------------------------------------------------------------------------------ guarded test cache
def check_test_opening(cfg: dict, opening: dict) -> dict:
    """The guard of the test cache: the TEST_OPENING STARTED record exists, re-hashes to ``opening["started_sha256"]``,
    names the freeze receipt ``opening["freeze_receipt_sha256"]``, that receipt file still re-hashes to it, and no
    COMPLETED record exists yet. Without all of this the test cache is refused."""
    started, completed = records(cfg, TEST_OPENING)
    if not isinstance(opening, dict) or not started.is_file():
        raise SealStop("the test cache needs the TEST_OPENING STARTED record (single opening)")
    if completed.exists():
        raise SealStop("the test opening has already completed; test is opened once")
    if file_sha256(started) != opening.get("started_sha256"):
        raise SealStop("the TEST_OPENING STARTED record differs from the job's own")
    rec = json.loads(started.read_bytes())
    freeze = frozen_dir(cfg) / FREEZE_NAME
    if (rec.get("freeze_receipt_sha256") != opening.get("freeze_receipt_sha256") or not freeze.is_file()
            or file_sha256(freeze) != rec.get("freeze_receipt_sha256")):
        raise SealStop("the test cache needs the verified freeze receipt named by the STARTED record")
    return {"started_sha256": opening["started_sha256"], "freeze_receipt_sha256": rec["freeze_receipt_sha256"]}


def build_test_cache(cfg: dict, inputs: dict[str, Path], out_dir: str | Path, workers: int, opening: dict,
                     code: dict[str, str], log=None) -> dict[str, Any]:
    """The test cache, inside the test-opening job only (guard first). The same members, record worker and receipt
    format as ``cache.build_cache`` (so ``cache.verify_cache(.., "test")`` verifies it); no folds; the receipt binds
    the opening. Any failing record stops the step."""
    guard = check_test_opening(cfg, opening)
    split, size = "test", int(cfg["imaging"]["canvas"])
    if size != 512:
        raise AD.AdapterError("the grid bottleneck needs the 512-pixel canvas")
    pf = float(cfg["targets"]["periphery_fraction"])
    gcfg = cfg["grouping"]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rec_path = out / C.receipt_name(split)
    if rec_path.exists():
        raise AD.AdapterError(f"{rec_path.name} exists; a cache is never rebuilt in place")
    index = AD.build_split_index(split, **inputs)
    n = len(index)
    names = C.member_names(split)
    canvas = np.lib.format.open_memmap(out / (names[1] + ".partial"), mode="w+", dtype=np.uint8, shape=(n, size, size, 3))
    lesion = np.zeros((n, 64, 64), np.float32)
    pattern = np.zeros((n, len(AD.PATTERNS), 64, 64), np.float32)
    bits = np.zeros((n, 8, AD.HASH_BITS), bool)
    hits = np.zeros((n, len(C.CENTRE_COLUMNS)), np.uint8)
    B, G, Q, failures = [None] * n, [None] * n, [None] * n, []
    rows = [{k: index.at[i, k] for k in ("image_id", "image_path", "superpixels_path", "mask_path", "features_path")}
            for i in range(n)]
    jobs = [(r, size, pf) for r in rows]
    pool = None
    if workers <= 1:
        results = map(C._worker, jobs)
    else:
        from multiprocessing import Pool
        pool = Pool(workers)
        results = pool.imap(C._worker, jobs, chunksize=4)
    try:
        for i, (res, err) in enumerate(results):
            if err is not None:
                failures.append(err)
                continue
            canvas[i] = res["canvas"]
            lesion[i] = C.coverage64(res["lesion_canvas"])
            pattern[i] = C.coverage64(res["pattern_canvas"])
            bits[i] = res["dhash"]
            hits[i] = res["centre_hits"]
            B[i], G[i], Q[i] = res["targets"], res["geometry"], res["qc"]
            if log and (i + 1) % 250 == 0:
                log.info("cache test: %d/%d", i + 1, n)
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
    ids = idx["image_id"].tolist()

    def parquet(name: str, df: pd.DataFrame) -> None:
        tmp = out / (name + ".partial")
        df.to_parquet(tmp, index=False)
        tmp.replace(out / name)

    Path(out / (names[1] + ".partial")).replace(out / names[1])
    for k, arr in ((2, lesion), (3, pattern), (7, bits), (8, hits)):
        np.save(out / (names[k] + ".partial.npy"), arr)
        Path(out / (names[k] + ".partial.npy")).replace(out / names[k])
    parquet(names[0], idx)
    parquet(names[4], pd.DataFrame(B).assign(image_id=ids)[["image_id", *AD.target_names()]])
    parquet(names[5], pd.DataFrame(G).assign(image_id=ids))
    parquet(names[6], pd.DataFrame(Q).assign(image_id=ids))
    sizes = Counter(Counter(groups).values())
    Bdf = pd.DataFrame(B)
    aggregates = {
        "n_images": n, "expected_images": cfg["data"]["expected_images"].get(split),
        "diagnosis_counts": idx["diagnosis"].value_counts().sort_index().to_dict(),
        "n_groups": len(set(groups)), "group_size_histogram": {str(k): v for k, v in sorted(sizes.items())},
        "pattern_present_counts": {p: int(Bdf[f"{p}_present"].sum()) for p in AD.PATTERNS},
        "groups_with_conflicting_diagnoses": int((idx.groupby("group_id")["diagnosis"].nunique() > 1).sum()),
        "test_opening": guard,
    }
    receipt = {"schema": C.RECEIPT_SCHEMA, "split": split, "created_utc": now_utc(), "run_id": cfg["run_id"],
               "config_sha256": cfg["_config_sha256"], "code_sha256": code, "ordered_id_sha256": hash_ids(ids),
               "canvas_payload_sha256": array_payload_sha256(np.load(out / names[1], mmap_mode="r")),
               "members": {m: file_sha256(out / m) for m in names}, "centre_point": C.CENTRE_POINT,
               "aggregates": aggregates, "label": LABEL}
    atomic_write_json(rec_path, receipt)
    return receipt


def labels_sha256(ids, Y: np.ndarray, B: np.ndarray) -> str:
    """The hash of the labels a step used (ordered ids, both heads, every target), for the freeze receipt."""
    h = hashlib.sha256()
    for i, y, b in zip(ids, Y, B, strict=True):
        h.update(f"{i}\t{json.dumps([float(v) for v in y])}\t{json.dumps([None if not np.isfinite(v) else float(v) for v in b])}\n".encode())
    return h.hexdigest()
