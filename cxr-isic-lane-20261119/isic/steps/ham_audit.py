#!/usr/bin/env python3
"""HAM10000 J1, LABEL-FREE (``isic2017/ham10000.py``; plan 20261121-181816Z section 2, addendum 1; PI FINAL 2038).

In order: refuse if any J1 output exists (create-only); the four raw files re-hash to their pins (the metadata is
hashed, never opened); the two image archives and the mask archive are extracted; the HAM cache is built; the ISIC
hash arrays are loaded label-free (train and validation via their cache receipts; test: the hash array only, its
cache receipt bound by file hash to the TEST_OPENING_COMPLETED record); the D4 audit; the per-image link record
``records/ham_links.npz`` (never copied); the aggregate ``DHASH_AUDIT_SUMMARY.json``. Prints words, counts and hashes
only. No ISIC image is decoded; no ISIC or HAM label is read. Exploratory, post hoc.

    python isic/steps/ham_audit.py --config isic/configs/isic2017.yaml --run-config isic/configs/isic2017_run.yaml \
        --ham-config isic/configs/isic2017_ham10000.yaml
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ISIC = Path(__file__).resolve().parents[1]
REPO = ISIC.parent
for _p in (str(REPO / "src"), str(ISIC), str(ISIC / "steps"), str(ISIC / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fit as FIT
import numpy as np
from isic2017 import ham10000 as H
from isic2017 import sealing as SE
from isic2017.common import code_sha256, file_sha256, get_logger, hash_ids


def run(cfg: dict, hcfg: dict, hcfg_sha: str, workers: int, log) -> dict:
    paths = H.ham_paths(cfg, hcfg)
    guard = H.WriteGuard(paths)
    summary_path = guard.new(paths["results"] / H.AUDIT_SUMMARY)       # create-only: J1 runs once
    links_path = guard.new(paths["records"] / H.LINKS)
    for k in ("extracted", "cache"):
        if paths[k].exists():
            raise H.HamStop(f"ham10000/{k} exists; J1 runs once (a rerun needs a written decision)")
    _, completed = SE.records(cfg, SE.TEST_OPENING)
    if not completed.is_file():
        raise H.HamStop("no TEST_OPENING_COMPLETED record: the ISIC test hash array is not bound")
    test_receipt_sha = json.loads(completed.read_bytes())["test_cache_receipt_sha256"]
    raw = H.verify_raw(paths, hcfg)
    skipped = H.extract(paths, hcfg, guard)
    log.info("ham extract done")
    rec = H.build_cache(cfg, hcfg, hcfg_sha, paths, guard, workers, skipped, log)
    ident = H.verify_cache(paths)
    log.info("ham cache done")
    isic = H.isic_hash_arrays(cfg, test_receipt_sha)
    thr = int(cfg["grouping"]["max_hamming"])
    ham_bits = np.load(paths["cache"] / H.CACHE_MEMBERS[4])
    dmin = H.audit_links(ham_bits, isic, thr, int(hcfg["audit_chunk"]))
    paths["records"].mkdir(parents=True, exist_ok=True)
    np.savez(links_path, dmin=dmin, ordered_id_sha256=np.array(hash_ids(ident["ids"])), max_hamming=np.array(thr))
    inputs = {"raw": raw, "ham_cache_receipt": ident["receipt_sha256"],
              "isic_dhash": {s: d["sha256"] for s, d in isic.items()},
              "isic_cache_receipt": {s: d["cache_receipt_sha256"] for s, d in isic.items()},
              "links_record": file_sha256(links_path)}
    summ = H.audit_summary(dmin, thr, inputs, code_sha256(H.CODE_FILES), cfg["_config_sha256"], hcfg_sha)
    paths["results"].mkdir(parents=True, exist_ok=True)
    sha = H.write_json(guard, summary_path, summ)
    log.info("HAM_AUDIT_DONE n_images %d links_total %d n_nonlinked %d summary_sha256 %s cache_receipt_sha256 %s",
             summ["n_images"], summ["links_total"], summ["n_nonlinked"], sha, ident["receipt_sha256"])
    return {"summary_sha256": sha, "cache_receipt": rec}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-config", required=True)
    ap.add_argument("--ham-config", required=True)
    ap.add_argument("--workers", type=int, default=None, help="default: the HAM config's cache_workers")
    a = ap.parse_args(argv)
    cfg = FIT.load_all(a.config, a.run_config)
    hcfg, hcfg_sha = H.load_ham_config(a.ham_config)
    log = get_logger("isic_ham_audit")
    run(cfg, hcfg, hcfg_sha, int(a.workers if a.workers is not None else hcfg["cache_workers"]), log)
    return 0


if __name__ == "__main__":
    sys.exit(main())
