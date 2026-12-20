#!/usr/bin/env python3
"""Step 15 (CPU) of the preliminary 2x2 run: the reported per-cell results (Codex review G2 M1, M2).

The reused pilot 01 steps s04, s05, s06, s07, s07b, s09 and s10 write their per-cell JSON into the internal folder
/artifacts/prelim01/<cell>/raw_results/ (never reported). This step checks the cell's admission and seal
(cxr_pilot.prelim_admit.check_cell), adapts each raw file at the preliminary boundary (cxr_pilot.prelim_schema.adapt:
p-value and criterion keys dropped, keys containing "gate" renamed) and writes the reported copy, validated, to
/artifacts/prelim01/results/<cell>/<same name>. Each reported file lists the dropped key paths and the renames.

    python pilot/steps/s15_prelim_cell_results.py --s03-config pilot/configs/prelim01.yaml --cell cnxt_grid \
        --root /artifacts/prelim01
    python pilot/steps/s15_prelim_cell_results.py --validate-tree /artifacts/prelim01/results
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cxr_pilot import prelim_admit as PA
from cxr_pilot import prelim_schema as PS

SCOPE = "train out-of-fold (5-fold patient-grouped cross-fitting on PadChest-GR train); descriptive; not the registered test-set H1/H2"
SOURCES = {"predictive_metrics.json": "s04", "transition_metrics.json": "s05", "semtra_metrics.json": "s06",
           "localization_metrics.json": "s07", "gradcam_diagnostics.json": "s07b", "review_checks.json": "s09",
           "review_controls.json": "s10"}


def adapt_file(raw_path: Path, out_path: Path, cell: str) -> dict:
    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    rep: dict = {}
    data = PS.adapt(raw, rep)
    out = {"label": PS.LABEL, "scope": SCOPE, "cell": cell, "source_step": SOURCES.get(raw_path.name, "unknown"),
           "source_sha256": PA.sha256_file(raw_path),
           "adapter": ("cxr_pilot.prelim_schema.adapt: p-value and criterion keys dropped (estimates with intervals "
                       "only, PI FINAL 20261118-1110 Q-M1); keys containing 'gate' renamed"),
           "dropped_key_paths": sorted(rep["dropped"]),
           "renamed_keys": sorted([list(x) for x in rep["renamed"]]),
           "data": data}
    PS.write_result(out_path, out)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate-tree")
    ap.add_argument("--s03-config")
    ap.add_argument("--cell", choices=PA.CELLS)
    ap.add_argument("--root", default="/artifacts/prelim01")
    a = ap.parse_args(argv)
    try:
        if a.validate_tree:
            done = PS.validate_tree(a.validate_tree)
            print(f"validated {len(done)} result JSON files")
            return 0
        if not (a.s03_config and a.cell):
            ap.error("--s03-config and --cell are required")
        ctx = PA.build_context(a.s03_config)
        if ctx.paths["artifacts"].resolve() != Path(a.root).resolve():
            raise PA.AdmissionError("ROOT_MISMATCH", "--root differs from paths.artifacts of the s03 config")
        PA.require_cells(ctx, [a.cell])
        root = Path(a.root)
        for name in PA.RAW_RESULT_FILES:
            adapt_file(root / a.cell / PA.RAW_RESULTS / name, root / "results" / a.cell / name, a.cell)
        print(f"{a.cell}: {len(PA.RAW_RESULT_FILES)} reported result files written")
        return 0
    except (PA.AdmissionError, PS.SchemaError) as exc:
        print(f"ERROR {getattr(exc, 'code', 'SCHEMA')} {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
