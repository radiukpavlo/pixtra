"""Stage entry of the G3 container C5+C6 (G3 design R5 sections 5, 6, 7.2): validation inference on the CPU and the
rule certification on validation_select anchors, from one command file (``prelim01.g3_c5_command/1``).

    python -B pilot/steps/s17_prelim_valsel_certify.py <c5_command.json>

Exit 0 when every requested cell finished (one C5_RESULT line on stdout: the receipt's sha256 and, per cell, the
status and output digests; no identifier, count or value of any validation record); exit 3 when a cell was refused
by its combination check (recorded in the receipt; "not certified (not run)"); exit 2 with only a fixed stop code.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RESULT_PREFIX = "C5_RESULT "


def main(argv: list[str] | None = None) -> int:
    sys.path[:0] = [str(REPO / "src"), str(REPO / "pilot")]
    from cxr_pilot.prelim_g3_stage import StageStop
    from cxr_pilot.prelim_infer import ENSEMBLE_RECEIPT, INFERENCE_RECEIPT, run_c5

    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("C5_STOP USAGE")
        return 2
    try:
        receipt = run_c5(argv[0])
    except StageStop as exc:
        print(f"C5_STOP {exc.code}")
        return 2
    cmd = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    name = ENSEMBLE_RECEIPT if receipt["mode"] == "ensemble" else INFERENCE_RECEIPT
    raw = (Path(cmd["paths"]["inference"]) / name).read_bytes()
    keep = ("status", "inference_sha256", "certification_sha256", "ensemble_sha256")
    cells = {c: {k: v for k, v in rec.items() if k in keep} | {"refusals": sorted(
        f"{m}:{r['code']}" for m, r in rec["combination"].items() if r["status"] != "PASS")}
        for c, rec in receipt["cells"].items()}
    print(RESULT_PREFIX + json.dumps({"mode": receipt["mode"], "receipt_sha256": hashlib.sha256(raw).hexdigest(),
                                      "cells": cells}, sort_keys=True, separators=(",", ":")))
    return 0 if all(rec["status"] == "DONE" for rec in receipt["cells"].values()) else 3


if __name__ == "__main__":
    raise SystemExit(main())
