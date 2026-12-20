#!/usr/bin/env python3
"""Step 2 (CPU): decode every train PNG once into a 512-pixel float32 canvas memmap in the cache volume.

    docker compose run --rm -e CUDA_VISIBLE_DEVICES= cxr python pilot/steps/s02_build_cache.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from cxr_pilot import imaging  # noqa: E402
from cxr_pilot.common import ensure_dirs, get_logger, hash_ids, load_config, sha256_file, write_manifest  # noqa: E402


def main() -> None:
    cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else None)
    p = ensure_dirs(cfg)
    log = get_logger("s02", p["artifacts"] / "cohort" / "s02.log")
    coh = pd.read_parquet(p["artifacts"] / "cohort" / "Y_cohort_padchest_gr_train.parquet")
    out = p["cache"] / "canvas_512.npy"
    idx = p["cache"] / "canvas_512_index.parquet"
    if out.exists() and idx.exists():
        log.info("cache exists: %s", out)
        return
    icfg = cfg["imaging"]
    infos = imaging.build_cache([str(p["images"] / i) for i in coh["image_id"]], out, icfg["canvas"],
                                tuple(icfg["percentiles"]), workers=8, log=log)
    df = pd.concat([coh[["sample_id", "image_id", "image_width", "image_height"]], pd.DataFrame(infos)], axis=1)
    df.to_parquet(idx, index=False)
    bad = df[~df["qc_decode_ok"]]
    log.info("canvas cache written: %d images, %d decode failures", len(df), len(bad))
    write_manifest(p["cache"] / "MANIFEST.s02.json", cfg, "s02_build_cache",
                   inputs={"ordered_id_sha256": hash_ids(coh["sample_id"])},
                   outputs={"canvas_512_index.parquet": sha256_file(idx)},
                   extra={"n": len(df), "decode_failures": bad["sample_id"].tolist()})


if __name__ == "__main__":
    main()
