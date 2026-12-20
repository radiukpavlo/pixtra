#!/usr/bin/env python3
"""Fetch and verify the two public ImageNet weight files of the ISIC study (MeluXina plan section 2 step 4; the Modal
route's data step). NOT RUN here. Exploratory, not pre-registered.

For each backbone in ``classifier.weights`` of the study config: the entry must equal ``configs/v4/models.yaml``
``backbones.<bb>`` (file name, SHA-256, bytes); the file is streamed from that entry's public URL with the reviewed
``download_isic2017.fetch`` (via ``.partial``, never overwriting) into ``paths.weights``, its bytes and SHA-256 must
equal the pins (a mismatch removes it and stops), and it is made read-only. An existing file is verified, never
fetched again.

    python isic/scripts/fetch_weights.py --config isic/configs/isic2017.yaml
"""
from __future__ import annotations

import argparse
import stat
import sys
from pathlib import Path

ISIC = Path(__file__).resolve().parents[1]
REPO = ISIC.parent
for _p in (str(ISIC), str(ISIC / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import yaml
from download_isic2017 import DownloadStop, fetch
from isic2017.common import file_sha256, load_config


def plan(cfg: dict, models: dict) -> list[dict]:
    out = []
    for bb, w in cfg["classifier"]["weights"].items():
        m = models["backbones"][bb]
        if (m["file"], str(m["sha256"]), int(m["bytes"])) != (w["file"], str(w["sha256"]), int(w["bytes"])):
            raise DownloadStop(f"{bb}: the study pin differs from configs/v4/models.yaml")
        if not str(m["url"]).startswith("https://") or not str(m["url"]).endswith("/" + w["file"]):
            raise DownloadStop(f"{bb}: the URL is not an https URL of {w['file']}")
        out.append({"backbone": bb, "file": w["file"], "url": m["url"], "sha256": str(w["sha256"]),
                    "bytes": int(w["bytes"])})
    return out


def fetch_all(items: list[dict], dest_dir: Path, fetcher=fetch, log=print) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    for it in items:
        dest = dest_dir / it["file"]
        fresh = not dest.exists()
        if fresh:
            got = fetcher(it["url"], dest)
            log(f"fetched {it['file']}: {got['bytes']} bytes, status {got['http_status']}")
        if dest.stat().st_size != it["bytes"] or file_sha256(dest) != it["sha256"]:
            if fresh:
                dest.unlink()
                raise DownloadStop(f"{it['file']} differs from its pinned bytes and SHA-256: removed")
            raise DownloadStop(f"{it['file']} exists and differs from its pin: kept for inspection")
        dest.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        log(f"verified {it['file']} sha256 {it['sha256']}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--models", default=str(REPO / "configs" / "v4" / "models.yaml"))
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    try:
        items = plan(cfg, yaml.safe_load(Path(a.models).read_text(encoding="utf-8")))
        fetch_all(items, Path(cfg["paths"]["weights"]))
    except DownloadStop as exc:
        print(f"WEIGHTS_STOP {exc}")
        return 2
    print("WEIGHTS_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
