#!/usr/bin/env python3
"""Step 14b (CPU, information only) of the preliminary 2x2 run: the pilot 01 versus rebuilt CheXmask train subset.

PI FINAL 20261118-1337 item 2: C0 found that the sha256 of the rebuilt CheXmask train subset differs from the pilot 01
file. That difference is information only; the next CPU container that has both files (C3) adds one aggregate
comparison. run_prelim_cpu.sh calls this step once, before the per-cell steps, only when PRELIM_CHEXMASK_COMPARE=1
(set by the launcher from the C3 command file of the first cell).

Inputs (both read only; paths from the s03 config):
    paths.pilot01_cache/chexmask_padchest_train.parquet   (pilot 01; /cache/pilot01 on the cxr_cache volume)
    paths.cache/chexmask_padchest_train.parquet           (rebuilt by C0; /artifacts/prelim01/cache)

Compared: row count; column names (file order and set) and dtypes; and a content sha256 per file. The content sha256
is computed on the rows sorted by ImageID (stable sort, file order among equal IDs), with the columns in a fixed order
(ImageID first, then the other names sorted): one JSON header line with the column names, then one JSON line per row
(missing values as null, numpy scalars as Python numbers). It is computed once over each file's own columns and once
over the columns both files share. Counts of shared and unshared ImageIDs are added.

Output: aggregates only (counts, names, dtypes, hashes); no row, ID or mask value is printed or written.
    /artifacts/prelim01/results/chexmask_subset_compare.json (paths.results; create-only, validated)
    one stdout line: CHEXMASK_SUBSET_COMPARE {...}
A difference is information only (exit 0). A missing or unreadable input, a missing ImageID column or an existing
output exits 2 with a fixed code and nothing written (fail closed: the comparison was requested).

    python pilot/steps/s14b_chexmask_subset_compare.py --s03-config pilot/configs/prelim01.yaml
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import yaml
from cxr_pilot import prelim_schema as PS

SUBSET = "chexmask_padchest_train.parquet"
OUT_NAME = "chexmask_subset_compare.json"
LINE = "CHEXMASK_SUBSET_COMPARE "
STOP = "CHEXMASK_SUBSET_COMPARE_STOP "
KEY = "ImageID"


class CompareStop(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def column_order(columns) -> list[str]:
    cols = [str(c) for c in columns]
    if KEY not in cols:
        raise CompareStop("NO_IMAGEID_COLUMN")
    return [KEY, *sorted(c for c in cols if c != KEY)]


def _canon(v):
    if v is None:
        return None
    if isinstance(v, (bytes, bytearray)):
        return bytes(v).hex()
    if isinstance(v, (list, tuple, np.ndarray)):
        return [_canon(x) for x in v]
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, (np.integer, int)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return None if np.isnan(v) else float(v)
    if v is pd.NaT or v is pd.NA:
        return None
    return str(v)


def content_sha256(df: pd.DataFrame, columns: list[str]) -> str:
    """sha256 of the rows sorted by ImageID (stable) with ``columns`` in this order (see the module docstring)."""
    order = df[KEY].astype(str).sort_values(kind="mergesort").index
    h = hashlib.sha256()
    h.update(json.dumps(columns, ensure_ascii=True).encode("ascii") + b"\n")
    for row in df.loc[order, columns].itertuples(index=False, name=None):
        h.update(json.dumps([_canon(v) for v in row], ensure_ascii=True).encode("ascii") + b"\n")
    return h.hexdigest()


def summary(df: pd.DataFrame, path: Path) -> dict:
    ids = df[KEY].astype(str)
    return {"file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "n_rows": len(df),
            "columns": [str(c) for c in df.columns], "dtypes": {str(c): str(t) for c, t in df.dtypes.items()},
            "n_distinct_image_ids": int(ids.nunique()), "n_duplicate_image_id_rows": int(ids.duplicated().sum()),
            "content_sha256": content_sha256(df, column_order(df.columns))}


def compare(pilot01: Path, rebuilt: Path) -> dict:
    frames = {}
    for name, p in (("pilot01", pilot01), ("rebuilt", rebuilt)):
        if not p.is_file():
            raise CompareStop("MISSING_" + name.upper())
        try:
            frames[name] = pd.read_parquet(p)
        except Exception:  # noqa: BLE001 - fixed code only; no message (it could quote content)
            raise CompareStop("UNREADABLE_" + name.upper()) from None
    a, b = frames["pilot01"], frames["rebuilt"]
    column_order(a.columns), column_order(b.columns)          # both must hold ImageID (fixed code otherwise)
    sa, sb = summary(a, pilot01), summary(b, rebuilt)
    common = [c for c in column_order(a.columns) if c in set(column_order(b.columns))]
    ca, cb = content_sha256(a, common), content_sha256(b, common)
    ia, ib = set(a[KEY].astype(str)), set(b[KEY].astype(str))
    return {
        "label": PS.LABEL, "step": "s14b_chexmask_subset_compare",
        "purpose": ("information only (PI FINAL 20261118-1337 item 2): the pilot 01 and the C0-rebuilt CheXmask train "
                    "subsets compared by aggregates; a difference does not stop C3"),
        "method": ("content_sha256: rows sorted by ImageID (stable), columns ImageID first then sorted names; one JSON "
                   "header line of column names and one JSON line per row (missing values null)"),
        "files": {"pilot01": sa, "rebuilt": sb},
        "common_columns": common,
        "content_sha256_common_columns": {"pilot01": ca, "rebuilt": cb},
        "image_ids": {"n_shared": len(ia & ib), "n_only_pilot01": len(ia - ib), "n_only_rebuilt": len(ib - ia)},
        "equal": {"file_sha256": sa["file_sha256"] == sb["file_sha256"], "n_rows": sa["n_rows"] == sb["n_rows"],
                  "column_set": set(sa["columns"]) == set(sb["columns"]), "column_order": sa["columns"] == sb["columns"],
                  "dtypes": sa["dtypes"] == sb["dtypes"], "content_sha256": sa["content_sha256"] == sb["content_sha256"],
                  "content_sha256_common_columns": ca == cb},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--s03-config", required=True)
    a = ap.parse_args(argv)
    try:
        paths = yaml.safe_load(Path(a.s03_config).read_text(encoding="utf-8"))["paths"]
        out = Path(paths["results"]) / OUT_NAME
        if out.exists():
            raise CompareStop("OUTPUT_EXISTS")
        res = compare(Path(paths["pilot01_cache"]) / SUBSET, Path(paths["cache"]) / SUBSET)
        out.parent.mkdir(parents=True, exist_ok=True)
        PS.write_result(out, res)
    except CompareStop as exc:
        print(STOP + exc.code)
        return 2
    except (OSError, KeyError, TypeError, ValueError) as exc:
        print(STOP + "ERROR_" + type(exc).__name__)
        return 2
    print(LINE + json.dumps({"equal": res["equal"], "image_ids": res["image_ids"],
                             "n_rows": {k: v["n_rows"] for k, v in res["files"].items()}},
                            sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
