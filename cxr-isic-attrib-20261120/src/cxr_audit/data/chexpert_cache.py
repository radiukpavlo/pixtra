"""S02, CheXpert part: the 384 x 384 float32 canvases for S05, in resumable shards (ADR-0004 decisions 31, 33 and 36).

The rows of :func:`cxr_audit.data.chexpert.load_rows` (zip order, then member offset) are cut into shards of
``shard_size`` consecutive rows of one zip. Each shard is built by one worker that reads its members front to back
(``zipfile`` checks every member's CRC-32), decodes them with the pinned Pillow decoder and writes
``shards/<id>.npy`` through a temporary file, ``fsync`` and a rename; its sidecar ``shards/<id>.json`` (row ids,
geometry, failures, SHA-256) is written last. A shard whose sidecar exists and whose SHA-256 still matches is skipped,
so a power cut costs only the shards in flight (decision 36). When every shard is complete the stage seals the cache:
``index.npz`` (row-aligned shard, offset, split, targets and mask), ``rows.csv`` (local keys; never printed or
uploaded), 20 cached canvases re-made on the fly and compared bit for bit, and ``manifest.json``.

Canvases live in the workstation's ``/cache`` volume and never leave the workstation (decision 31). Printed output
holds counts and hashes only.
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import struct
import sys
import time
import zipfile
import zlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from cxr_audit.data.canvas import CANVAS_PRETRAIN, decode_gray8, to_canvas
from cxr_audit.data.chexpert import (
    RECEIPT,
    Row,
    load_rows,
    release_check,
    uignore_targets,
)
from cxr_audit.provenance.hashing import sha256_file
from cxr_audit.provenance.status import fsync_dir, utc_now, write_json_atomic

DEFAULT_OUT = "/cache/canvases/chexpert384"
MANIFEST_SCHEMA = "cxr_audit.chexpert_canvas_manifest/1"
GEOMETRY = ("image_w", "image_h", "p_lo", "p_hi", "scale_x", "scale_y", "pad_x", "pad_y", "canvas_w", "canvas_h")
SPLIT_CODES = {"train": 0, "valid": 1}

_ZIPS: dict[str, zipfile.ZipFile] = {}


def _zip(path: str) -> zipfile.ZipFile:
    if path not in _ZIPS:
        _ZIPS[path] = zipfile.ZipFile(path)
    return _ZIPS[path]


BLOCK_BYTES = 128 << 20      # one sequential read per block of consecutive members (an HDD seeks once per block)
_LOCAL_HEADER = 30


def read_members(path: str, names: Sequence[str]) -> list[bytes]:
    """The uncompressed bytes of ``names`` (in offset order) from one zip, read in large sequential blocks.

    Each member's size and CRC-32 are checked against the central directory, as ``zipfile`` does; a member whose
    local header does not fit the block, or that is not stored or deflated, is read through ``zipfile`` instead.
    """

    zf = _zip(path)
    infos = [zf.getinfo(n) for n in names]
    out: list[bytes] = []
    with open(path, "rb", buffering=0) as fh:
        k = 0
        while k < len(infos):
            start = infos[k].header_offset
            j = k
            while j + 1 < len(infos) and infos[j + 1].header_offset - start < BLOCK_BYTES:
                j += 1
            last = infos[j]
            end = last.header_offset + _LOCAL_HEADER + len(last.orig_filename.encode()) + len(last.extra) + 4096                 + last.compress_size
            fh.seek(start)
            buf = fh.read(end - start)
            for zi in infos[k:j + 1]:
                off = zi.header_offset - start
                head = buf[off:off + _LOCAL_HEADER]
                if len(head) < _LOCAL_HEADER or head[:4] != b"PK" or zi.compress_type not in (0, 8):
                    out.append(zf.read(zi))
                    continue
                n_name, n_extra = struct.unpack("<HH", head[26:30])
                begin = off + _LOCAL_HEADER + n_name + n_extra
                comp = buf[begin:begin + zi.compress_size]
                if len(comp) != zi.compress_size:
                    out.append(zf.read(zi))
                    continue
                data = zlib.decompress(comp, -15) if zi.compress_type == 8 else comp
                if len(data) != zi.file_size or zlib.crc32(data) != zi.CRC:
                    raise zipfile.BadZipFile("member size or CRC-32 differs from the central directory")
                out.append(data)
            k = j + 1
    return out


def plan_shards(rows: Sequence[Row], shard_size: int) -> list[dict[str, Any]]:
    """Shards of consecutive rows of one zip, ids ``z<zip index>-<k>``, interleaved across zips for parallel reads."""

    by_zip: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        by_zip.setdefault(r.zip_name, []).append(i)
    per_zip = []
    for zno, (name, ids) in enumerate(by_zip.items(), start=1):
        per_zip.append([{"id": f"z{zno}-{k // shard_size:04d}", "zip": name, "row_ids": ids[k:k + shard_size]}
                        for k in range(0, len(ids), shard_size)])
    out = []
    for k in range(max(len(s) for s in per_zip)):
        out.extend(s[k] for s in per_zip if k < len(s))
    return out


def _shard_valid(npy: Path, meta: Path) -> dict[str, Any] | None:
    if not (npy.is_file() and meta.is_file()):
        return None
    try:
        m = json.loads(meta.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if npy.stat().st_size != m.get("bytes") or sha256_file(npy) != m.get("sha256"):
        return None
    return m


def _build_shard(task: dict[str, Any]) -> dict[str, Any]:
    out = Path(task["out"]) / "shards"
    npy, meta = out / f"{task['id']}.npy", out / f"{task['id']}.json"
    t0 = time.perf_counter()
    done = _shard_valid(npy, meta)
    if done is not None:
        return {"id": task["id"], "status": "verified", "n": done["n"], "failures": len(done["failures"]),
                "seconds": time.perf_counter() - t0}
    size = task["size"]
    try:
        blobs: list[bytes | None] = list(read_members(task["zip_path"], [m for _, m in task["members"]]))
    except zipfile.BadZipFile:
        blobs = [None] * len(task["members"])          # re-read member by member, so the failure is pinned to its row
    zf = _zip(task["zip_path"])
    canvases = np.zeros((len(task["members"]), size, size), dtype=np.float32)
    geometry: dict[str, list[Any]] = {g: [] for g in GEOMETRY}
    failures = []
    for i, (row_id, member) in enumerate(task["members"]):
        try:
            data = blobs[i] if blobs[i] is not None else zf.read(member)
            blobs[i] = None
            canvas, geom = to_canvas(decode_gray8(data), size)
            canvases[i] = canvas
        except Exception as exc:  # noqa: BLE001 - every failure is listed (by row id and type), never dropped
            failures.append({"row_id": row_id, "error": type(exc).__name__})
            geom = {}
        for g in GEOMETRY:
            geometry[g].append(geom.get(g))
    out.mkdir(parents=True, exist_ok=True)
    tmp = npy.with_name(f".{npy.name}.tmp")
    with open(tmp, "wb") as fh:
        np.lib.format.write_array(fh, canvases, allow_pickle=False)
        fh.flush()
        os.fsync(fh.fileno())
    tmp.replace(npy)
    fsync_dir(out)
    write_json_atomic(meta, {"shard": task["id"], "zip": task["zip_name"], "n": len(task["members"]),
                             "row_ids": [r for r, _ in task["members"]], "canvas": size, "dtype": "float32",
                             "bytes": npy.stat().st_size, "sha256": sha256_file(npy), "geometry": geometry,
                             "failures": failures, "built_utc": utc_now()})
    return {"id": task["id"], "status": "built", "n": len(task["members"]), "failures": len(failures),
            "seconds": time.perf_counter() - t0}


def _versions() -> dict[str, Any]:
    import PIL
    from PIL import features

    return {"python": sys.version.split()[0], "numpy": np.__version__, "pillow": PIL.__version__,
            "libjpeg_turbo": features.version("libjpeg_turbo")}


def _check_cached(rows: Sequence[Row], index: dict[str, np.ndarray], shard_ids: Sequence[str], out: Path, root: Path,
                  size: int, n: int, seed: int) -> dict[str, Any]:
    """Re-make ``n`` seeded rows on the fly and compare them bit for bit with the cache."""

    rng = np.random.default_rng(seed)
    ok = np.flatnonzero(~index["failed"])
    picks = sorted(rng.choice(ok, size=min(n, ok.size), replace=False).tolist())
    equal = 0
    for i in picks:
        r = rows[i]
        fresh, _ = to_canvas(decode_gray8(_zip(str(root / r.zip_name)).read(r.member)), size)
        cached = np.load(out / "shards" / f"{shard_ids[index['shard'][i]]}.npy", mmap_mode="r")[index["offset"][i]]
        equal += bool(np.array_equal(fresh, cached))
    return {"checked": len(picks), "bitwise_equal": equal, "seed": seed}


def _seal(rows: Sequence[Row], shards: Sequence[dict[str, Any]], out: Path, root: Path, size: int, cfg: dict[str, Any],
          release: dict[str, Any], timing: dict[str, Any], run_git: dict[str, Any] | None = None) -> dict[str, Any]:
    from cxr_audit.config import config_record, v4_config_path
    from cxr_audit.provenance.manifest import git_state

    n = len(rows)
    shard_of = np.full(n, -1, dtype=np.int32)
    offset = np.full(n, -1, dtype=np.int32)
    failed = np.zeros(n, dtype=bool)
    entries = []
    for s_idx, s in enumerate(shards):
        m = json.loads((out / "shards" / f"{s['id']}.json").read_text(encoding="utf-8"))
        if m["row_ids"] != s["row_ids"]:
            raise RuntimeError(f"shard {s['id']}: rows differ from the plan")
        shard_of[m["row_ids"]] = s_idx
        offset[m["row_ids"]] = np.arange(m["n"], dtype=np.int32)
        for f in m["failures"]:
            failed[f["row_id"]] = True
        entries.append({"id": s["id"], "n": m["n"], "bytes": m["bytes"], "sha256": m["sha256"],
                        "failures": len(m["failures"])})
    if (shard_of < 0).any():
        raise RuntimeError("rows without a shard")
    targets, mask = uignore_targets(np.array([r.codes for r in rows], dtype=np.float64))
    split = np.array([SPLIT_CODES[r.split] for r in rows], dtype=np.int8)
    index = {"shard": shard_of, "offset": offset, "failed": failed, "split": split, "targets": targets, "mask": mask,
             "codes": np.array([r.codes for r in rows], dtype=np.float32)}
    tmp = out / ".index.npz.tmp"
    with open(tmp, "wb") as fh:
        np.savez(fh, **index)
        fh.flush()
        os.fsync(fh.fileno())
    tmp.replace(out / "index.npz")
    tmp = out / ".rows.csv.tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["row_id", "split", "key", "zip", "member"])
        w.writerows([i, r.split, r.key, r.zip_name, r.member] for i, r in enumerate(rows))
        fh.flush()
        os.fsync(fh.fileno())
    tmp.replace(out / "rows.csv")
    fsync_dir(out)
    check = _check_cached(rows, index, [s["id"] for s in shards], out, root, size, 20, 20261017)
    if check["checked"] != check["bitwise_equal"]:
        raise RuntimeError("cached canvases differ from on-the-fly preprocessing")
    from cxr_audit.data.chexpert_qc import confirm_failures
    eligibility = confirm_failures(rows, failed, root, out, size)
    manifest = {
        "schema": MANIFEST_SCHEMA, "stage": "S02", "dataset": "chexpert", "created_utc": utc_now(), "canvas": size,
        "dtype": "float32", "pipeline": "same_as_finetune: 0.5/99.5 percentile scaling, long-side letterbox, zero pad",
        "rows": {"train": int((split == 0).sum()), "valid": int((split == 1).sum()),
                 "train_patients": len({r.key.split("/", 1)[0] for r in rows if r.split == "train"})},
        "expected_counts": cfg["source"]["expected_counts"], "decode_failures": int(failed.sum()),
        "failed_row_ids": np.flatnonzero(failed).tolist(), "shards": entries,
        "eligibility": eligibility,
        "index_sha256": sha256_file(out / "index.npz"), "rows_csv_sha256": sha256_file(out / "rows.csv"),
        "release_check": release, "crc32_checked_on_read": True, "cached_vs_on_the_fly": check,
        "config": config_record(v4_config_path("pretraining")), "versions": _versions(),
        "git": run_git if run_git is not None else git_state(),
        "timing": timing, "location": "workstation_only (decision 31)",
    }
    write_json_atomic(out / "manifest.json", manifest)
    return manifest


def chexpert_canvas_cache(*, out: str | None = None, workers: int = 7, shard_size: int = 512,
                          receipt: str | None = None, max_shards: int | None = None, root: str | None = None,
                          **_: Any) -> dict[str, Any]:
    """Build (or resume) the CheXpert canvas cache and seal it once every shard is complete.

    ``max_shards`` builds only the first shards of the plan (a throughput test); the cache is then left unsealed.
    """

    from multiprocessing import get_context

    from cxr_audit.config import load_v4
    from cxr_audit.provenance.manifest import git_state

    run_git = git_state()
    if run_git["dirty"] is not False:
        raise PermissionError("commit reviewed changes before S02; a clean start is required by SOP-05")
    cfg = load_v4("pretraining")
    size = int(cfg["input"]["canvas"])
    if size != CANVAS_PRETRAIN:
        raise ValueError(f"input.canvas is {size}, expected {CANVAS_PRETRAIN}")
    root_dir = Path(root or cfg["source"]["container_dir"])
    out_dir = Path(out or DEFAULT_OUT)
    t0 = time.perf_counter()
    release = release_check(cfg, root_dir, receipt or RECEIPT)
    rows = load_rows(cfg, root_dir)
    shards = plan_shards(rows, shard_size)
    t_plan = time.perf_counter() - t0
    todo = shards[:max_shards] if max_shards else shards
    need = sum(len(s["row_ids"]) for s in todo) * size * size * 4
    have = sum((out_dir / "shards" / f"{s['id']}.npy").stat().st_size
               for s in todo if (out_dir / "shards" / f"{s['id']}.npy").is_file())
    out_dir.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(out_dir).free
    if need - have > 0.95 * free:
        raise PermissionError(f"{(need - have) / 2**30:.1f} GiB still to write, {free / 2**30:.1f} GiB free in {out_dir}")
    for stale in (out_dir / "shards").glob(".*.tmp") if (out_dir / "shards").is_dir() else ():
        stale.unlink()
    tasks = [{"out": str(out_dir), "id": s["id"], "zip_name": s["zip"], "zip_path": str(root_dir / s["zip"]),
              "size": size, "members": [(i, rows[i].member) for i in s["row_ids"]]} for s in todo]
    print(f"S02 chexpert: {len(rows)} rows, {len(shards)} shards ({len(tasks)} in this run), {workers} workers, "
          f"{need / 2**30:.1f} GiB of canvases", flush=True)
    counts = {"built": 0, "verified": 0}
    images = failures = 0
    t1 = time.perf_counter()
    with get_context("fork").Pool(workers) as pool:
        for k, res in enumerate(pool.imap_unordered(_build_shard, tasks, chunksize=1), start=1):
            counts[res["status"]] += 1
            failures += res["failures"]
            if res["status"] == "built":
                images += res["n"]
            if k % 10 == 0 or k == len(tasks):
                rate = images / max(time.perf_counter() - t1, 1e-9)
                left = sum(len(t["members"]) for t in tasks) * (1 - k / len(tasks))
                eta = left / rate / 60 if rate else float("nan")
                print(f"S02 chexpert: {k}/{len(tasks)} shards ({counts['built']} built, {counts['verified']} verified), "
                      f"{rate:.1f} images/s, failures {failures}, about {eta:.0f} min left", flush=True)
    timing = {"plan_seconds": round(t_plan, 1), "build_seconds": round(time.perf_counter() - t1, 1),
              "images_built": images, "images_per_second": round(images / max(time.perf_counter() - t1, 1e-9), 2),
              "workers": workers, "shard_size": shard_size}
    if max_shards:
        return {"stage": "S02", "dataset": "chexpert", "sealed": False, "shards": counts, "failures": failures,
                "timing": timing}
    manifest = _seal(rows, shards, out_dir, root_dir, size, cfg, release, timing, run_git=run_git)
    return {k: manifest[k] for k in ("stage", "dataset", "rows", "decode_failures", "cached_vs_on_the_fly",
                                     "index_sha256", "timing")} | {"sealed": True, "shards": len(shards),
                                                                   "manifest": str(out_dir / "manifest.json")}
