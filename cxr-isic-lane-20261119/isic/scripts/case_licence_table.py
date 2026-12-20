#!/usr/bin/env python3
"""Step P1 of the ISIC case figure (PI FINAL 1655 item 15): the OUTCOME-BLIND licence table, on the PC.

It reads the pinned rule record (``--rule`` with ``--expect-rule-sha256``) and, from the raw folder, ONLY the train
Part 3 CSV (pinned bytes and SHA-256 checked first), from which it takes the image ids (no diagnosis is used or
printed). It then queries the ISIC Archive API v2 licence of EVERY train image, in the rule's salted order, one at a
time, with the A.8 query code (own User-Agent, no credentials, no redirect, no retry, at least 1 s apart). No
decision, map or image exists or is read at this point, so the table cannot depend on the outcome.

Usage::

    python isic/scripts/case_licence_table.py --config isic/configs/isic2017.yaml --raw <raw folder> \\
        --rule <CASE_FIGURE_RULE.json> --expect-rule-sha256 <hex> --out <folder>/CASE_LICENCE_TABLE.json \\
        --log <folder>/case_licence_queries.jsonl

``--out`` and ``--log`` must not exist. Exit 0 with ``CASE_LICENCE_TABLE_OK sha256 <hex>``; exit 2 with
``CASE_LICENCE_TABLE_STOP <reason>``. Prints counts only (no id, no licence of a named image).
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from pathlib import Path

ISIC = Path(__file__).resolve().parents[1]
if str(ISIC) not in sys.path:
    sys.path.insert(0, str(ISIC))

from isic2017 import adapter as AD
from isic2017 import case_figure as CF
from isic2017 import figure_select as FS
from isic2017 import figures as FG
from isic2017.common import load_config, now_utc

REPO = ISIC.parent
RECORDS_ROOT = "__PIXTRA_DRIVE_ROOT_82179DA17054__/isic2017-data/records"


def _inside(p: Path, base: Path) -> bool:
    try:
        p.resolve().relative_to(base.resolve())
        return True
    except ValueError:
        return False


def run(config: str, raw: str, rule_path: str, expect: str, out: str, log: str | None, interval: float,
        fetch: FS.Fetch, sleep=time.sleep, clock=time.monotonic, now=now_utc,
        records_root: str = RECORDS_ROOT) -> tuple[bytes, dict]:
    if interval < FS.MIN_INTERVAL_S:
        raise CF.CaseFigureError(f"--interval below {FS.MIN_INTERVAL_S} s")
    out_p, records = Path(out), Path(records_root)
    for p, what in ((out_p, "the table"), (Path(log) if log else None, "the log")):
        if p is not None:
            if os.path.lexists(p):
                raise CF.CaseFigureError(f"{what} {p} exists; it is never overwritten")
            if not p.parent.is_dir():
                raise CF.CaseFigureError(f"the folder of {what} {p} does not exist")
            # LOW-1 (integrator 161430Z): a folder STRICTLY under the records root (P2's guard_out rule), never the
            # clone
            if not _inside(p.parent, records) or p.parent.resolve() == records.resolve() or _inside(p, REPO):
                raise CF.CaseFigureError(f"{what} must go into a folder under the records root")
    rule, rule_sha = CF.load_rule(rule_path, expect)
    cfg = load_config(config)
    spec = FG.train_spec(cfg, "part3", ".csv")
    ids = sorted(FG.part3_from_bytes(FG.read_verified(raw, spec), spec["name"]))
    expected = cfg["data"]["expected_images"]["train"]
    if len(ids) != expected:
        raise CF.CaseFigureError(f"{len(ids)} train ids, expected {expected}")
    log_fh = open(log, "x", encoding="ascii", newline="\n") if log else None   # noqa: SIM115 (closed below)
    try:
        q = FS._Querier(CF.URL_TEMPLATE, fetch, interval, sleep, clock, now, log_fh)
        table = CF.build_table(ids, rule, rule_sha, q.query, FS.assess, now, log=q.log)
    finally:
        if log_fh is not None:
            log_fh.close()
    CF.validate_table(table, rule, rule_sha, ids)
    data = CF.record_bytes(table)
    FS.write_exclusive(out_p, data)
    return data, table["counts"]


def main(argv: list[str] | None = None, fetch: FS.Fetch | None = None, sleep=None) -> int:
    ap = argparse.ArgumentParser(description="ISIC case figure, step P1: the outcome-blind licence table")
    ap.add_argument("--config", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--rule", required=True)
    ap.add_argument("--expect-rule-sha256", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--log", default=None)
    ap.add_argument("--interval", type=float, default=FS.MIN_INTERVAL_S)
    ap.add_argument("--records-root", default=RECORDS_ROOT)
    a = ap.parse_args(argv)
    kw = {} if sleep is None else {"sleep": sleep}
    try:
        data, counts = run(a.config, a.raw, a.rule, a.expect_rule_sha256, a.out, a.log, a.interval,
                           fetch or FS.urllib_fetch, records_root=a.records_root, **kw)
    except (CF.CaseFigureError, FS.FigureSelectStop, FG.FigureRecordError, AD.AdapterError, OSError) as exc:
        print(f"CASE_LICENCE_TABLE_STOP {type(exc).__name__}: {exc}")
        return 2
    print("CASE_LICENCE_TABLE_COUNTS " + " ".join(f"{k} {counts[k]}" for k in CF.OUTCOMES))
    print(f"CASE_LICENCE_TABLE_OK {Path(a.out).name} sha256 {hashlib.sha256(data).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
