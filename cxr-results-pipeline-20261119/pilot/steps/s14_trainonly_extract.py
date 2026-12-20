#!/usr/bin/env python3
"""Step 14 of the preliminary 2x2 run (Codex review G2 H1, option A): the train-only extract of PadChest-GR.

Reads the restricted master table, grounded-report JSON and projection table with
``cxr_pilot.release_trainonly`` (no sealed payload is parsed) and writes, atomically (staging directory, then one
rename), under OUT:

    master_table_train.csv  projection_train.csv  grounded_reports_train.json  MANIFEST.json

MANIFEST.json holds the SHA-256 and size of each file, the counts, and the study count per split taken from the
split column only. The train study and patient counts and the per-split study counts must equal the Git-tracked
pilot 01 cohort summary (pilot/results/pilot01/cohort_summary.json); any mismatch exits non-zero and leaves no OUT.

The C3 wrapper (run_prelim_cpu.sh) reads only this extract, never the original release files, and calls
``--verify OUT`` before any step. Errors print a fixed code and the exception class only (no path, no identifier).

    python pilot/steps/s14_trainonly_extract.py --config pilot/configs/pilot01.yaml --out /artifacts/prelim01/release_train
    python pilot/steps/s14_trainonly_extract.py --verify /artifacts/prelim01/release_train
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cxr_pilot import release_trainonly as RT

SUMMARY = Path(__file__).resolve().parents[1] / "results" / "pilot01" / "cohort_summary.json"


def _summary(path: Path) -> tuple[dict, str]:
    import hashlib
    raw = path.read_bytes()
    return json.loads(raw.decode("utf-8")), hashlib.sha256(raw).hexdigest()


def run(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--out", help="output directory of the extract (must not exist)")
    g.add_argument("--verify", help="verify an existing extract directory and exit")
    ap.add_argument("--config", help="config whose paths.master_table / release_json / projection are the sources")
    ap.add_argument("--master-table")
    ap.add_argument("--release-json")
    ap.add_argument("--projection")
    ap.add_argument("--cohort-summary", default=str(SUMMARY))
    a = ap.parse_args(argv)
    summary, summary_sha = _summary(Path(a.cohort_summary))
    if a.verify:
        man = RT.verify_extract(a.verify, summary)
        print(f"extract verified: {man['counts']['train_studies']} train studies; split counts "
              f"{man['split_study_counts']}")
        return 0
    src = {}
    if a.config:
        import yaml
        with open(a.config, encoding="utf-8") as fh:
            src = yaml.safe_load(fh)["paths"]
    master = a.master_table or src.get("master_table")
    release = a.release_json or src.get("release_json")
    proj = a.projection or src.get("projection")
    if not (master and release and proj):
        raise RT.ExtractError("SOURCES_MISSING", "master table, release JSON and projection are all required")
    ex = RT.extract_release(master, release, proj)
    RT.check_against_summary(ex.split_study_counts, ex.counts, summary)     # before anything is written
    man = RT.write_extract(ex, a.out, extra={"cohort_summary_sha256": summary_sha,
                                             "label": "preliminary, single seed, development-stage"})
    RT.verify_extract(a.out, summary)
    print(f"extract written: {man['counts']}")
    return 0


def main() -> int:
    try:
        return run()
    except RT.ExtractError as exc:
        print(f"ERROR {exc.code} {type(exc).__name__}", file=sys.stderr)
        return 2
    except Exception as exc:          # noqa: BLE001 - fixed code and class only; never a path or an identifier
        print(f"ERROR UNEXPECTED {type(exc).__name__}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
