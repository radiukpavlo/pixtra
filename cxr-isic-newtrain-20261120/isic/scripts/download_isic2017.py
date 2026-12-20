#!/usr/bin/env python3
"""Gated download, checksum record, verification and safe extraction of the 12 ISIC 2017 files (design plan 2.2).

NOT RUN in phase 1. It runs on MeluXina only, after PI step (b) (licence) and the integrator's go, which the lane
records by writing the gate file whose first line is exactly ``download.gate_line`` of the run config. Without that
file every network mode refuses before opening a connection.

Modes:

* ``--download``: for each file in ``data.files`` of the study config, stream ``<download.base_url><name>`` with the
  client's own default identity (PI FINAL 1500) into ``<raw>/<name>.partial`` while hashing it, then rename. An
  existing complete file is never overwritten: it is re-hashed against the receipt instead. Afterwards the receipt
  ``<receipts>/download_receipt.json`` lists for every file: split, kind, URL, the response status and final URL
  (review B-M2; ``"local-file"`` for the file:// URLs of the synthetic tests), bytes, SHA-256, the published rounded
  size and, for ZIPs, the member count and the SHA-256 of the central-directory listing (saved beside it). A failed
  fetch publishes no file; its bounded status and reason go to the receipt's ``failures`` list and the run stops.
* ``--verify``: re-hash every file against the receipt (no network) and against the identities pinned in
  ``data.files`` of the study config (design plan 2.2): a null pin or any difference is a stop.
* ``--extract``: after a passing verify, extract each TRAIN and VALIDATION ZIP into ``<extracted>/<split>/<kind>``
  (refusing absolute paths, ``..`` and links; the target folder must not exist) and copy each Part 3 CSV to
  ``<extracted>/<split>/part3.csv``. The TEST files are never extracted here: their content is read once, in the
  test-opening job (design plan section 10; reviews M7 and B-H1). For TEST items this script reads only raw bytes
  (SHA-256) and the ZIP central directory (names, sizes, CRC-32); it never opens, extracts or copies a member.

The SHA-256 values are then pinned into ``isic/configs/isic2017.yaml`` by a separate reviewed commit (by hand, from
the receipt); this script never edits a config. Exploratory, not pre-registered.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ISIC = Path(__file__).resolve().parents[1]
if str(ISIC) not in sys.path:
    sys.path.insert(0, str(ISIC))

import yaml
from isic2017.common import (
    atomic_write_json,
    file_sha256,
    load_config,
    now_utc,
)

RECEIPT = "download_receipt.json"
SCHEMA = "isic2017.download_receipt/1"


class DownloadStop(RuntimeError):
    """Fail-closed stop of the download script."""


def plan(cfg: dict, run: dict) -> list[dict]:
    base = run["download"]["base_url"]
    if not base.startswith("https://") or not base.endswith("/"):
        raise DownloadStop("download.base_url must be an https:// folder URL")
    out = []
    for split, kinds in cfg["data"]["files"].items():
        for kind, f in kinds.items():
            out.append({"split": split, "kind": kind, "name": f["name"], "url": base + f["name"],
                        "published_size": f["published_size"],
                        "pinned": {"bytes": f.get("bytes"), "sha256": f.get("sha256")}})
    names = [p["name"] for p in out]
    if len(set(names)) != len(names) or len(out) != 12:
        raise DownloadStop("the config must name 12 distinct files")
    return out


def check_gate(gate_file: str | Path | None, gate_line: str) -> None:
    if not gate_file or not Path(gate_file).is_file():
        raise DownloadStop("no licence gate file: the PI's licence confirmation and the integrator's go come first")
    first = Path(gate_file).read_text(encoding="utf-8").splitlines()[:1]
    if first != [gate_line]:
        raise DownloadStop("the gate file's first line is not the configured gate line")


LOCAL_STATUS = "local-file"          # the status convention for file:// URLs (synthetic tests only)


class FetchFailed(DownloadStop):
    """A fetch that published no file; ``status`` and ``reason`` are bounded for the receipt."""

    def __init__(self, status: int | str | None, reason: object) -> None:
        self.status, self.reason = status, str(reason)[:200]
        super().__init__(f"fetch failed: status {status}: {self.reason}")


def fetch(url: str, dest: Path, chunk: int = 1 << 22) -> dict:
    """Stream ``url`` into ``dest`` via ``dest.partial``; returns bytes, sha256, the response status and the final URL
    (after redirects). An existing dest is an error; any failure removes the partial file and raises FetchFailed."""
    if dest.exists():
        raise DownloadStop(f"{dest.name} exists; it is verified, never overwritten")
    part = dest.with_name(dest.name + ".partial")
    h, n = hashlib.sha256(), 0
    try:
        with urllib.request.urlopen(url, timeout=120) as resp, open(part, "wb") as fh:
            status = resp.status if resp.status is not None else LOCAL_STATUS
            final_url = resp.geturl()
            local = url.startswith("file:")
            if (local and status != LOCAL_STATUS) or (not local and status != 200):
                raise FetchFailed(status, "the response status is not 200")
            expected = resp.headers.get("Content-Length")
            for b in iter(lambda: resp.read(chunk), b""):
                fh.write(b)
                h.update(b)
                n += len(b)
            fh.flush()
            os.fsync(fh.fileno())
        if expected is not None and int(expected) != n:
            raise FetchFailed(status, f"received {n} bytes, Content-Length {expected}")
    except urllib.error.HTTPError as exc:
        part.unlink(missing_ok=True)
        raise FetchFailed(exc.code, exc.reason) from None
    except urllib.error.URLError as exc:
        part.unlink(missing_ok=True)
        raise FetchFailed(None, exc.reason) from None
    except FetchFailed:
        part.unlink(missing_ok=True)
        raise
    except OSError as exc:
        part.unlink(missing_ok=True)
        raise FetchFailed(None, f"{type(exc).__name__}: {exc}") from None
    os.replace(part, dest)
    return {"bytes": n, "sha256": h.hexdigest(), "http_status": status, "final_url": final_url}


def _unsafe(name: str) -> bool:
    p = Path(name)
    return name.startswith(("/", "\\")) or p.is_absolute() or ".." in p.parts or ":" in name


def zip_listing(path: Path) -> list[list]:
    """Central-directory listing [name, size, crc32]; refuses unsafe member names and symbolic links."""
    with zipfile.ZipFile(path) as z:
        rows = []
        for i in z.infolist():
            if _unsafe(i.filename) or (i.external_attr >> 16) & 0o170000 == 0o120000:
                raise DownloadStop(f"{path.name}: unsafe member {i.filename!r}")
            rows.append([i.filename, i.file_size, f"{i.CRC:08x}"])
    return rows


def listing_sha256(rows: list[list]) -> str:
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode("utf-8")).hexdigest()


def download(items: list[dict], raw: Path, receipts: Path, log=print) -> dict:
    raw.mkdir(parents=True, exist_ok=True)
    rec_path = receipts / RECEIPT
    old = json.loads(rec_path.read_text(encoding="utf-8")) if rec_path.exists() else {"files": {}}
    files, failures = dict(old.get("files", {})), list(old.get("failures", []))
    for it in items:
        dest = raw / it["name"]
        if dest.exists():
            if it["name"] not in files or file_sha256(dest) != files[it["name"]]["sha256"]:
                raise DownloadStop(f"{it['name']} exists without a matching receipt entry")
            log(f"present and verified: {it['name']}")
            continue
        start = now_utc()
        try:
            got = fetch(it["url"], dest)
        except FetchFailed as exc:
            failures.append({"name": it["name"], "url": it["url"], "status": exc.status, "reason": exc.reason,
                             "start_utc": start, "end_utc": now_utc()})
            atomic_write_json(rec_path, {"schema": SCHEMA, "updated_utc": now_utc(), "files": files,
                                         "failures": failures})
            raise
        n, digest = got["bytes"], got["sha256"]
        entry = {**it, **got, "start_utc": start, "downloaded_utc": now_utc()}
        if it["name"].endswith(".zip"):
            rows = zip_listing(dest)                        # central directory only, for every split
            atomic_write_json(receipts / f"zip_listing_{it['name']}.json", rows)
            entry.update(zip_members=len(rows), zip_listing_sha256=listing_sha256(rows))
        files[it["name"]] = entry
        log(f"downloaded {it['name']}: {n} bytes sha256 {digest}")
        atomic_write_json(rec_path, {"schema": SCHEMA, "updated_utc": now_utc(), "files": files,
                                     "failures": failures})
    return {"schema": SCHEMA, "files": files, "failures": failures}


def verify(items: list[dict], raw: Path, receipts: Path) -> dict:
    rec = json.loads((receipts / RECEIPT).read_text(encoding="utf-8"))
    if rec.get("schema") != SCHEMA or set(rec["files"]) != {it["name"] for it in items}:
        raise DownloadStop("the download receipt does not list exactly the 12 configured files")
    for it in items:
        e, f = rec["files"][it["name"]], raw / it["name"]
        if not f.is_file() or f.stat().st_size != e["bytes"] or file_sha256(f) != e["sha256"]:
            raise DownloadStop(f"{it['name']} differs from the download receipt")
        if it["name"].endswith(".zip") and listing_sha256(zip_listing(f)) != e["zip_listing_sha256"]:
            raise DownloadStop(f"{it['name']}: the ZIP listing differs from the receipt")
        pin = it.get("pinned") or {}
        if pin.get("bytes") is None or pin.get("sha256") is None:
            raise DownloadStop(f"{it['name']}: no pinned bytes and SHA-256 in the study config (design plan 2.2)")
        if (pin["bytes"], pin["sha256"]) != (e["bytes"], e["sha256"]):
            raise DownloadStop(f"{it['name']} differs from the identity pinned in the study config: a STOP")
    return rec


def extract(items: list[dict], raw: Path, extracted: Path, layout: dict, log=print) -> None:
    """TRAIN and VALIDATION only. A TEST item is never opened, extracted or copied (reviews M7 and B-H1): its
    content is read once, in the freeze-bound test-opening job."""
    for it in items:
        if it["split"] not in ("train", "validation"):
            log(f"not extracted (sealed until the test opening): {it['name']}")
            continue
        src = raw / it["name"]
        if it["kind"] == "part3":
            dest = extracted / it["split"] / layout["part3"]
            if dest.exists():
                raise DownloadStop(f"{dest} exists")
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)
            continue
        dest = extracted / it["split"] / layout[it["kind"]]
        if dest.exists():
            raise DownloadStop(f"{dest} exists; extraction never merges into an existing folder")
        zip_listing(src)                                    # refuses unsafe names before anything is written
        dest.mkdir(parents=True)
        with zipfile.ZipFile(src) as z:
            for info in z.infolist():
                target = (dest / info.filename).resolve()
                if dest.resolve() not in target.parents and target != dest.resolve():
                    raise DownloadStop(f"{it['name']}: member escapes the target folder")
                z.extract(info, dest)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-config", required=True)
    ap.add_argument("--gate-file", default=None)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--download", action="store_true")
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--extract", action="store_true")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    run = yaml.safe_load(Path(a.run_config).read_text(encoding="utf-8"))
    items = plan(cfg, run)
    p = {k: Path(v) for k, v in cfg["paths"].items()}
    receipts = p["root"] / "receipts"
    try:
        if a.download:
            check_gate(a.gate_file, run["download"]["gate_line"])
            receipts.mkdir(parents=True, exist_ok=True)
            download(items, p["raw"], receipts)
            verify(items, p["raw"], receipts)
        elif a.verify:
            verify(items, p["raw"], receipts)
        else:
            verify(items, p["raw"], receipts)
            extract(items, p["raw"], p["extracted"], run["layout"])
    except DownloadStop as exc:
        print(f"DOWNLOAD_STOP {exc}")
        return 2
    print("DOWNLOAD_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
