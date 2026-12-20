#!/usr/bin/env python3
"""C4 of the HAM10000 post-run check, WORDS ONLY (plan 20261121-181816Z section 6, addendum 1 LOW-1; Claude main
183841Z section 1 (d)). For each of the two copied outputs, ``DHASH_AUDIT_SUMMARY.json`` and ``HAM_RESULTS.json``:

* KEYS: the key paths (``ham10000.key_paths``: '/'-joined, list items '[]', digit runs '#') are EXACTLY the expected
  set below. The results set is built from the AN return names: every entry ``analysis.classification`` (variant
  ``full``) and ``analysis.localisation`` (Grad-CAM; the exact grid in grid cells, NE in GAP cells) return, per cell
  and subset, with the subset counts and the NE blocks. The synthetic end-to-end run of
  ``tests/test_isic2017_ham10000.py`` checks it against the code's output (3193 paths there). Any other or missing
  key is a CHECK_STOP, including a shape change on site (e.g. an empty subset);
* LISTS: no list longer than a CI pair;
* STRINGS: every string is an allowed word below, a SHA-256 or a UTC stamp (no id, path or free text);
* n_ge_2: every count (``ham10000.COUNT_KEYS``, ``links_total``, each ``links_by_split`` value) is 0 or >= 2.

Prints one line per file with the four verdicts and then ``C4_OK`` (exit 0) or ``C4_FAIL`` (exit 1). Never prints a
value. A FAIL is a CHECK_STOP to Claude main.

    python isic/scripts/ham_results_check.py --dir <root>/results/external_ham10000
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ISIC = Path(__file__).resolve().parents[1]
if str(ISIC) not in sys.path:
    sys.path.insert(0, str(ISIC))

from isic2017 import adapter as AD
from isic2017 import ham10000 as H

# ------------------------------------------------------------------------------------------------ the AN return names
# analysis.stat_ci (every classification metric) and analysis._gw_ne (every localisation estimate; the value form on
# the lesion region, the NE form on the four absent pattern regions). '#' replaces digit runs ("ci95" -> "ci#").
STAT = ("value", "ci#", "interval_ne", "n_finite_replicates", "n_ne_replicates", "n_rows")
GW_VALUE = (*STAT, "n_ne")
GW_NE = ("value", "ne", "n_rows", "n_ne")
HEAD0_METRICS = ("auroc", "ap", "brier", "ece_equal_mass", "calibration_intercept", "calibration_slope",
                 "sensitivity", "specificity")
HEAD1_METRICS = ("auroc", "ap")
HEAD_COUNTS = ("n_rows", "n_positive")
REGION_COUNTS = ("n_images", "n_zero_positive_mass_ne")
SUBSET_COUNTS = ("n_images", "n_mel", "n_lesions")
RESULTS_TOP = ("/schema", "/created_utc", "/label", "/point", "/seed", "/variant", "/primary_subset",
               "/sensitivity_subset", "/subset_n_images", "/subset_n_images/non_linked", "/subset_n_images/full",
               "/bootstrap", "/bootstrap/unit", "/bootstrap/n_boot", "/bootstrap/seed", "/cells",
               "/sk_head", "/sk_head/status", "/sk_head/reason", "/pattern_endpoints", "/pattern_endpoints/status",
               "/pattern_endpoints/reason", "/rules", "/rules/status", "/rules/reason", "/audit_summary_sha#",
               "/ham_cache_receipt_sha#", "/freeze_receipt_sha#", "/analysis_decisions_sha#")
AUDIT_TOP = ("/schema", "/created_utc", "/label", "/label_free", "/point", "/n_images", "/links_total",
             "/links_by_split", "/links_by_split/train", "/links_by_split/validation", "/links_by_split/test",
             "/n_nonlinked", "/max_hamming", "/hash", "/links_count", "/config_sha#", "/ham_config_sha#",
             "/inputs_sha#", "/inputs_sha#/raw", "/inputs_sha#/raw/HAM#_images_part_#.zip",
             "/inputs_sha#/raw/HAM#_segmentations_lesion_tschandl.zip", "/inputs_sha#/raw/HAM#_metadata",
             "/inputs_sha#/ham_cache_receipt", "/inputs_sha#/isic_dhash", "/inputs_sha#/isic_cache_receipt",
             *(f"/inputs_sha#/{k}/{s}" for k in ("isic_dhash", "isic_cache_receipt") for s in H.ISIC_SPLITS),
             "/inputs_sha#/links_record", "/code_sha#")


def _m(name: str) -> str:
    return H._DIGITS.sub("#", name)


def _block(prefix: str, fields) -> set[str]:
    return {prefix, *(f"{prefix}/{_m(f)}" for f in fields)}


def _region(gw) -> set[str]:
    out = {"", *(f"/{c}" for c in REGION_COUNTS), "/centre_baseline", "/centre_baseline/mass_share_grid",
           "/centre_baseline/pointing_source", "/uniform_baseline"}
    for pre in ("", "/centre_baseline", "/uniform_baseline"):
        for k in ("mass_share", "pointing"):
            out |= _block(f"{pre}/{k}", gw)
    return out


def _localisation() -> set[str]:
    out = {"", "/resolution", "/n_maps"} | {"/lesion" + p for p in _region(GW_VALUE)}
    for pat in AD.PATTERNS:
        out |= {f"/{pat}" + p for p in _region(GW_NE)}
    return out


def _subset(grid: bool) -> set[str]:
    out = {"", *(f"/{c}" for c in SUBSET_COUNTS), "/classification", "/classification/full", "/localisation",
           "/localisation/model"}
    for head, metrics in zip(AD.HEADS, (HEAD0_METRICS, HEAD1_METRICS), strict=True):
        pre = f"/classification/full/{head}"
        out |= _block(pre, HEAD_COUNTS)
        for k in metrics:
            out |= _block(f"{pre}/{k}", STAT)
    out |= {"/localisation/gradcam" + p for p in _localisation()}
    out |= ({"/localisation/exact_grid" + p for p in _localisation()} if grid
            else _block("/localisation/exact_grid", ("status", "reason")))
    return out


def results_keys(cells=("cnxt_grid", "cnxt_gap", "rn50_grid", "rn50_gap")) -> frozenset[str]:
    out = set(RESULTS_TOP)
    for cell in cells:
        pre = f"/cells/{_m(cell)}"
        out |= {pre, f"{pre}/subsets"}
        for sub in H.SUBSETS:
            out |= {f"{pre}/subsets/{sub}" + p for p in _subset(cell.endswith("_grid"))}
    return frozenset(out)


EXPECTED_AUDIT_KEYS = frozenset({*AUDIT_TOP, *(f"/code_sha#/{_m(f)}" for f in H.CODE_FILES)})
EXPECTED_RESULTS_KEYS = results_keys()
ALLOWED_STRINGS = frozenset({"NE", "full", "non_linked", "lesion_id", "images", "full_resolution_mask_centre_pixel",
                             H.LABEL, H.POINT, H.HASH_WORD, H.MODEL_WORD, H.AUDIT_SCHEMA, H.RESULTS_SCHEMA,
                             H.NE_GAP_EXACT, H.NE_EMPTY, H.NE_SK, H.NE_PATTERN, H.NE_RULES})
EXPECTED = {H.AUDIT_SUMMARY: EXPECTED_AUDIT_KEYS, H.RESULTS: EXPECTED_RESULTS_KEYS}


def check_dir(folder: str | Path) -> dict[str, dict[str, bool]]:
    """The four verdicts per output file; a missing or unreadable file fails all four."""
    out = {}
    for name, keys in EXPECTED.items():
        try:
            doc = json.loads((Path(folder) / name).read_bytes())
        except (OSError, ValueError):
            doc = None
        out[name] = (H.words_check(doc, keys, ALLOWED_STRINGS) if isinstance(doc, dict)
                     else dict.fromkeys(("keys", "lists", "strings", "n_ge_2"), False))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    a = ap.parse_args(argv)
    res = check_dir(a.dir)
    for name, v in res.items():
        print(f"{name} KEYS {'ok' if v['keys'] else 'FAIL'} LISTS {'ok' if v['lists'] else 'FAIL'} "
              f"STRINGS {'ok' if v['strings'] else 'FAIL'} n_ge_2={'ok' if v['n_ge_2'] else 'FAIL'}")
    ok = all(all(v.values()) for v in res.values())
    print("C4_OK" if ok else "C4_FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
