#!/usr/bin/env python3
"""C0 of the preliminary 2x2 run (PI FINALs 20261118-1137 item 1, -1041 and -1059; CPU, before any GPU use): rebuild
the train cohort and all canvases from source with the reviewed pilot 01 code, verify the rebuilt inputs, check both
trunks and the four cells, and write ONE JSON receipt (aggregate counts and hashes only, no identifier, no path).

The rebuild and its checks are in ``cxr_pilot.prelim_rebuild`` (order of reads: the split and ID columns first and
every non-train row dropped before any label, finding or pixel is parsed; every image path checked over ALL rows
before the first PNG is opened). Outputs: paths.release_train (train-only extract), paths.cohort (Y, B, heads.json,
cohort_summary.json, MANIFEST.s01.json) and paths.cache (canvas_512.npy, canvas_512_index.parquet, the CheXmask
subset, MANIFEST.s02.json), all under /artifacts/prelim01.

Trusted references (never derived from the candidate files): pilot/results/pilot01/cohort_summary.json, tracked in
Git at the protocol tag (ordered-ID hash, study and patient counts, the auxiliary head list, the per-fold role counts,
the named label totals); the pinned ``pilot01_inputs`` of the config; the S05 trunk digests in configs/v4/models.yaml.
The comparison with the pilot 01 cohort and cache (/artifacts/pilot01, /cache/pilot01) and with the tracked summary
as a whole is information only (``recorded``), never a pass/fail condition.

The hashes of the REBUILT cohort parquet files, heads.json, the canvas index and the canvas payload are recorded
under ``recorded.inputs``; s03_prelim_fold.py re-hashes paths.cohort / paths.cache and refuses to run when they differ
from a passed receipt. Errors are reported by fixed codes and exception classes only. Exit 0 only when every check
passes. ``--out`` also writes the receipt atomically. stdout holds only the receipt; progress goes to stderr.

    python -B pilot/steps/s00_prelim_verify.py --config pilot/configs/prelim01.yaml --workers 4 \
        --out /ckpt/prelim01/C0_RECEIPT.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cxr_pilot.common import PILOT, environment, load_config, sha256_file
from cxr_pilot.prelim_rebuild import (  # noqa: F401 - re-exported for the tests and reviewers
    MAX_WORKERS,
    SAMPLE_ID_PREFIX,
    all_ok,
    canvas_payload,
    contained_png,
    fold_structure,
    heads_match,
    image_binding_ok,
    label_totals_match,
    paths_contained,
    pre_decode_gate,
    role_counts_match,
    run_c0,
)

TRACKED_SUMMARY = PILOT / "results" / "pilot01" / "cohort_summary.json"


def stderr_logger() -> logging.Logger:
    log = logging.getLogger("c0")
    if not log.handlers:
        h = logging.StreamHandler(sys.stderr)
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%Y-%m-%dT%H:%M:%S"))
        log.addHandler(h)
        log.setLevel(logging.INFO)
        log.propagate = False
    return log


def rebuild_and_verify(cfg: dict, workers: int, log) -> tuple[dict, dict, list | None]:
    raw = TRACKED_SUMMARY.read_bytes()
    tracked, tracked_sha = json.loads(raw.decode("utf-8")), hashlib.sha256(raw).hexdigest()
    checks, recorded, heads = run_c0(cfg, tracked, tracked_sha, workers, log)
    recorded["tracked_summary_sha256"] = tracked_sha
    return checks, recorded, heads


def trunk_and_cell_checks(cfg: dict, checks: dict, n_heads: int | None) -> None:
    from cxr_audit.config import load_v4
    pinned = load_v4("models")["chexpert_pretrained_init"]
    for bb, key in (("convnext_tiny", "convnext_tiny_seed17"), ("resnet50", "resnet50_seed17")):
        t = cfg["trunks"][bb]
        f = Path(t["path"])
        try:
            checks[f"trunk_{bb}"] = (f.stat().st_size == t["bytes"] == pinned[key]["bytes"]
                                     and sha256_file(f) == t["sha256"] == pinned[key]["sha256"])
        except Exception as exc:  # noqa: BLE001 - reported in the receipt
            checks[f"trunk_{bb}"] = f"error class {type(exc).__name__}"
    if n_heads:
        import torch
        from cxr_pilot.prelim import CELL_IDS, build_prelim_cell
        torch.manual_seed(0)
        for cell in CELL_IDS:
            try:
                m = build_prelim_cell(cfg, cell, n_heads).eval()
                with torch.no_grad():
                    logits, A = m(torch.zeros(1, 3, 512, 512))
                checks[f"cell_{cell}"] = (tuple(A.shape) == (1, m.a_dim) and tuple(logits.shape) == (1, n_heads)
                                          and bool(torch.isfinite(A).all()) and bool(torch.isfinite(logits).all()))
            except Exception as exc:  # noqa: BLE001 - reported in the receipt
                checks[f"cell_{cell}"] = f"error class {type(exc).__name__}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--workers", type=int, default=MAX_WORKERS, help=f"1..{MAX_WORKERS} processes")
    ap.add_argument("--out", default=None, help="also write the receipt here (atomic)")
    a = ap.parse_args()
    if not 1 <= a.workers <= MAX_WORKERS:
        ap.error(f"--workers must be 1..{MAX_WORKERS}")
    cfg = load_config(a.config)
    log = stderr_logger()
    try:
        checks, recorded, heads = rebuild_and_verify(cfg, a.workers, log)
    except Exception as exc:  # noqa: BLE001 - report, never raise
        checks, recorded, heads = {"c0_error": f"error class {type(exc).__name__}"}, {}, None
    trunk_and_cell_checks(cfg, checks, len(heads) if heads else None)
    passed = all(all_ok(v) for v in checks.values())
    env = environment()
    receipt = {"step": "s00_prelim_verify", "c0": "rebuild from source (PI FINAL 20261118-1137 item 1)",
               "config_sha256": cfg["_config_sha256"], "passed": passed,
               "checks": checks, "recorded": recorded, "torch": env.get("torch"),
               "torchvision": env.get("torchvision"), "numpy": env.get("numpy"), "PIL": env.get("PIL"),
               "cuda_visible_devices": env.get("CUDA_VISIBLE_DEVICES"),
               "label": "preliminary, single seed, development-stage"}
    print(json.dumps(receipt, sort_keys=True, default=str))
    if a.out:
        from cxr_pilot.prelim import atomic_write_json
        atomic_write_json(a.out, receipt)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
