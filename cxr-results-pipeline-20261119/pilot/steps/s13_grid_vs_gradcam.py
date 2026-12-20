#!/usr/bin/env python3
"""Step 13 (CPU) of the preliminary 2x2 run (PI FINAL 20261118-1041): exact grid attribution versus Grad-CAM.

On held-out core-positive images with official boxes (the s07 population: Y_pcgr_core = 1, box geometry OBSERVED,
every positive core finding boxed), per cell and pooled over the five outer folds:

* exact grid attribution (grid cells only): pointing of the argmax 4x4 cell of the positive part of the core-head
  cell contributions, centroid error and box mass share;
* Grad-CAM of the core head (all four cells): s07 pixel pointing on the upsampled 16x16 map, the same 4x4-cell
  pointing rule as the grid (matched resolution), centroid error and box mass share;
* paired grid minus Grad-CAM differences within each grid cell, with a patient-cluster bootstrap;
* the registered centre-point null (baseline_centre) and a supplementary uniform map
  (baseline_uniform_supplementary) with the same tie policy;
* the cascading model-randomisation control: the same metrics on gradcam_rand_* / grid_contrib_rand_* maps
  (rows in rand_rows.npy) and the observed change from the trained model on the same images (no pass criterion).

Scope and admission: only the cells named with ``--cells``; each must pass ``cxr_pilot.prelim_admit.check_cell``
(all five folds admitted under s03's identity, and a current C3 cell seal). The official boxes come only from the
train-only extract (``cxr_pilot.release_trainonly.verify_config_paths`` before ``load_release``). Every fold's maps
are validated before use (lengths and shapes, finite values, unique in-range row IDs equal to the fold's held-out
rows; randomisation rows equal to the fold's held-out core positives), and every eligible randomisation row must join
exactly once to a trained row; any violation, or a missing required input, exits non-zero with aggregate mismatch
counts (no identifier). Only the defined exclusion (not core positive, geometry not OBSERVED, or a core finding without
an official box) is a normal skip; an empty eligible population is a typed NE.

Box rectangles and the canvas mapping are those of s07 (core_rectangles, cam_to_native, cam_summaries, inside are
imported, not copied). Only fold0..fold4 are read; a full-train fit under <cell>/full/ is ignored. Aggregates only:
no per-image value or identifier is written; estimates with intervals only (no p-value). Everything is
"preliminary, single seed, development-stage".

    python pilot/steps/s13_grid_vs_gradcam.py /artifacts/prelim01/config_aggregate.yaml \
        --s03-config pilot/configs/prelim01.yaml --cells cnxt_grid cnxt_gap
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from cxr_pilot import evaluate as EV
from cxr_pilot import prelim_admit as PA
from cxr_pilot import prelim_schema as PS
from cxr_pilot import release_trainonly as RT
from cxr_pilot.common import (
    ensure_dirs,
    get_logger,
    load_config,
    read_json,
    sha256_file,
    write_json,
    write_manifest,
)

LABEL = "preliminary, single seed, development-stage"
CELLS = ("cnxt_grid", "cnxt_gap", "rn50_grid", "rn50_gap")
GRID_CELLS = ("cnxt_grid", "rn50_grid")
CANVAS = 512
N_GRID = 4
VARIANTS = ("head", "head_last_stage")
BOOT_OFFSET_MAIN = 13      # PatientBootstrap seed evaluation.boot_seed + 13 (trained maps)
BOOT_OFFSET_RAND = 17      # PatientBootstrap seed evaluation.boot_seed + 17 (randomisation images)
CAM_SHAPE = (16, 16)       # Grad-CAM of the last trunk stage on the 512 canvas (stride 32)
GRID_SHAPE = (N_GRID, N_GRID)
EXIT_INPUTS = 2
SUMMARY = Path(__file__).resolve().parents[1] / "results" / "pilot01" / "cohort_summary.json"

DEFINITION = {
    "label": LABEL,
    "scope": "train out-of-fold held-out images (5-fold patient-grouped cross-fitting on PadChest-GR train); descriptive",
    "population": ("held-out core positives of each fold (Y_pcgr_core = 1) with box_union_fraction__state OBSERVED "
                   "and official boxes on every positive core finding (s07: semantics.core_rectangles not None)"),
    "box_coordinates": ("exactly s07: official core rectangles [x0, y0, x1, y1] as fractions of the image width and "
                        "height (letterbox removed); a point (x, y) is inside when x0 <= x <= x1 and y0 <= y <= y1"),
    "canvas_mapping": ("512 x 512 letterboxed canvas, row 0 at the top. A 4x4 grid cell (i = row, j = column) is the "
                       "128 x 128 px square [128 j, 128 (j + 1)) x [128 i, 128 (i + 1)); a Grad-CAM 16x16 cell is "
                       "32 x 32 px (4 x 4 Grad-CAM cells per grid cell). Canvas pixel (u, v) maps to image fractions "
                       "x = (u - pad_x) / canvas_w, y = (v - pad_y) / canvas_h from the s02 canvas index; a cell "
                       "rectangle is clipped to [0, 1] and is empty when it lies wholly in the padding"),
    "grid_map": ("exact core-head per-cell logit contributions (grid_contrib_*.npy, n x 4 x 4) are signed; the map is "
                 "their positive part max(c, 0), used for pointing, centroid and mass share"),
    "gradcam_map": ("s07: ReLU Grad-CAM 16x16 map; pixel pointing, centroid and mass share on s07.cam_to_native "
                    "(bilinear upsampling to the canvas, letterbox crop); 4x4-cell pointing on the 4x4 block sums of "
                    "the 16x16 map"),
    "hit_cell": ("4x4-cell pointing hit: the argmax cell's image rectangle (clipped, non-empty) intersects at least "
                 "one official core rectangle with positive area (min(x1) > max(x0) and min(y1) > max(y0)); an "
                 "argmax cell wholly in the padding is a miss"),
    "hit_pixel": "s07 pointing game: the argmax pixel of the native map is inside an official core rectangle",
    "ties": "argmax ties resolve to the lowest flat (row-major) index, for every map and baseline",
    "zero_map": "a map with no positive value (all <= 0) is a miss for every pointing metric, has no centroid or mass share, and is counted in n_zero_maps",
    "centroid_error": "Euclidean distance (image fractions) of the native-map mass centroid (s07.cam_summaries) from the reference box centroid (B box_centroid_x/y)",
    "mass_share": "share of native-map mass on pixels whose centre lies inside the union of official core rectangles",
    "baseline_centre": ("the registered pointing null: the image centre point (0.5, 0.5) is inside an official core "
                        "rectangle (s10 hit_centre); pixel_hit"),
    "baseline_uniform_supplementary": ("supplementary: a uniform map on the same images; tie rule lowest flat index, "
                                       "so 4x4-cell pointing takes cell (0, 0) (top-left; a miss when it is wholly "
                                       "padding) and pixel pointing takes pixel (0, 0); centroid error and mass share "
                                       "(= box area share of the image)"),
    "randomisation": ("maps recomputed by s03 after re-initialising the head, then the head and the last trunk stage "
                      "(seed classifier.randomization_seed), on held-out core positives; reported as the observed "
                      "change trained minus randomised on the same images, with no pass/fail criterion"),
    "interval": ("patient-weighted mean (mean within patient, then over patients) with a 95 % percentile patient-cluster "
                 "bootstrap (n_boot = evaluation.n_boot; seed evaluation.boot_seed + 13 for trained maps, + 17 for the "
                 "randomisation images); paired differences use the same draws for both maps; estimates with "
                 "intervals only"),
    "ne": "NE = not estimable: a typed result for an intentionally empty eligible population, with its reason",
}


class InputMismatch(RuntimeError):
    """A required input is missing or inconsistent; ``counts`` holds aggregate mismatch counts only."""

    def __init__(self, code: str, counts: dict | None = None) -> None:
        super().__init__(f"{code} {counts or {}}")
        self.code, self.counts = code, counts or {}


# ----------------------------------------------------------------------------------------------- pure functions
def grid_cell_rect(i: int, j: int, info: dict, canvas: int = CANVAS, n: int = N_GRID):
    """Image-fraction rectangle (x0, y0, x1, y1) of grid cell (row i, column j), clipped; None if wholly padding."""
    step = canvas / n
    px, py = float(info["pad_x"]), float(info["pad_y"])
    w, h = float(info["canvas_w"]), float(info["canvas_h"])
    x0, x1 = max((j * step - px) / w, 0.0), min(((j + 1) * step - px) / w, 1.0)
    y0, y1 = max((i * step - py) / h, 0.0), min(((i + 1) * step - py) / h, 1.0)
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)


def rect_hits(rect, boxes) -> bool:
    """Positive-area intersection of a rectangle with any box (touching edges do not count)."""
    if rect is None:
        return False
    x0, y0, x1, y1 = rect
    return bool(any(min(x1, b[2]) > max(x0, b[0]) and min(y1, b[3]) > max(y0, b[1]) for b in boxes))


def argmax_cell(m: np.ndarray):
    """(row, column) of the maximum, ties to the lowest flat index; None for a zero map (no positive value)."""
    if not np.any(m > 0):
        return None
    i, j = np.unravel_index(int(np.argmax(m)), m.shape)
    return int(i), int(j)


def block_sum(m: np.ndarray, n: int = N_GRID) -> np.ndarray:
    """Sum an (H, W) map into n x n equal blocks (16x16 Grad-CAM -> 4x4 canvas cells)."""
    H, W = m.shape
    return m.reshape(n, H // n, n, W // n).sum(axis=(1, 3))


def cell_hit(m4: np.ndarray, info: dict, boxes) -> tuple[float, bool]:
    """4x4-cell pointing hit and the zero-map flag."""
    ij = argmax_cell(m4)
    if ij is None:
        return 0.0, True
    return float(rect_hits(grid_cell_rect(ij[0], ij[1], info), boxes)), False


def grid_to_native(m4: np.ndarray, info: dict, canvas: int = CANVAS) -> np.ndarray:
    """Piecewise-constant canvas map of a 4x4 grid map, letterbox cropped (same crop as s07.cam_to_native)."""
    k = canvas // m4.shape[0]
    up = np.kron(m4, np.ones((k, k)))
    y0, x0 = int(info["pad_y"]), int(info["pad_x"])
    return up[y0:y0 + int(info["canvas_h"]), x0:x0 + int(info["canvas_w"])]


def box_mask(h: int, w: int, boxes) -> np.ndarray:
    """Pixels of an (h, w) native map whose centre lies inside any box (s07 inclusive convention)."""
    xs, ys = (np.arange(w) + 0.5) / w, (np.arange(h) + 0.5) / h
    m = np.zeros((h, w), dtype=bool)
    for b in boxes:
        m |= ((ys >= b[1]) & (ys <= b[3]))[:, None] & ((xs >= b[0]) & (xs <= b[2]))[None, :]
    return m


def mass_share(m: np.ndarray, mask: np.ndarray) -> float:
    tot = float(m.sum())
    return float(m[mask].sum() / tot) if tot > 0 else np.nan


# ----------------------------------------------------------------------------------------------- per-image metrics
def map_metrics(native: np.ndarray, m4: np.ndarray, info: dict, boxes, ref, mask, summaries, inside,
                with_pixel: bool) -> dict:
    """Pointing, centroid error and mass share of one non-negative map (native crop and its 4x4 cell map)."""
    hc, zero = cell_hit(m4, info, boxes)
    out = {"cell_hit": hc, "zero": float(zero or not np.any(native > 0))}
    if out["zero"]:
        out.update(cell_hit=0.0, centroid_err=np.nan, mass_share=np.nan)
        if with_pixel:
            out["pixel_hit"] = 0.0
        return out
    cs = summaries(native)
    out["centroid_err"] = float(np.hypot(cs["cx"] - ref[0], cs["cy"] - ref[1]))
    out["mass_share"] = mass_share(native, mask)
    if with_pixel:
        out["pixel_hit"] = float(inside(cs["argmax"], boxes))      # s07: np.argmax, lowest flat index on ties
    return out


def summarise(bs: EV.PatientBootstrap, v: np.ndarray) -> tuple[dict, np.ndarray]:
    v = np.asarray(v, dtype=np.float64)
    ok = np.isfinite(v)
    pt, rp = bs.pw_mean(np.nan_to_num(v), ok)
    lo, hi, _ = EV.ci(rp)
    return {"patient_weighted": pt, "ci": [lo, hi], "image_level": float(np.nanmean(v)) if ok.any() else None,
            "n": int(ok.sum())}, rp


def paired(bs: EV.PatientBootstrap, a: np.ndarray, b: np.ndarray) -> dict:
    """Patient-weighted mean of a - b over images where both are finite, with the paired bootstrap interval."""
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    return summarise(bs, d)[0]


def table(bs, cols: dict) -> dict:
    return {k: summarise(bs, v)[0] for k, v in cols.items()}


# ----------------------------------------------------------------------------------------------- input validation
def _ids(a: np.ndarray) -> bool:
    return a.ndim == 1 and np.issubdtype(a.dtype, np.integer)


def _maps_bad(maps: dict, n_rows: int, shape: tuple) -> dict:
    bad = {"map_length_mismatch": 0, "map_shape_invalid": 0, "nonfinite_maps": 0}
    for m in maps.values():
        if m is None:
            continue
        if m.ndim != 3 or tuple(m.shape[1:]) != shape:
            bad["map_shape_invalid"] += 1
            continue
        if m.shape[0] != n_rows:
            bad["map_length_mismatch"] += 1
            continue
        bad["nonfinite_maps"] += int((~np.isfinite(m).all(axis=(1, 2))).sum())
    return bad


def validate_fold_maps(cams: np.ndarray, crow: np.ndarray, contr: np.ndarray | None, held_rows: np.ndarray,
                       n: int) -> None:
    """Trained maps of one fold: lengths and shapes, finite values, unique in-range row IDs equal to the fold's
    held-out rows (s03 attributes every held-out image). Raises InputMismatch with aggregate counts."""
    if not _ids(crow):
        raise InputMismatch("TRAINED_ROWS_NOT_INTEGER_VECTOR")
    bad = {**_maps_bad({"gradcam": cams}, len(crow), CAM_SHAPE),
           **{f"grid_{k}": v for k, v in _maps_bad({"grid": contr}, len(crow), GRID_SHAPE).items()},
           "duplicate_ids": int(len(crow) - len(np.unique(crow))),
           "ids_out_of_range": int(((crow < 0) | (crow >= n)).sum()),
           "ids_not_heldout": len(np.setdiff1d(crow, held_rows)),
           "heldout_ids_missing": len(np.setdiff1d(held_rows, crow))}
    if any(bad.values()):
        raise InputMismatch("TRAINED_MAPS_INVALID", bad)


def validate_rand_maps(rrows: np.ndarray, maps: dict, expected_rows: np.ndarray, n: int) -> None:
    """Randomisation maps of one fold: lengths and shapes, finite values, unique in-range row IDs equal to the
    fold's held-out core positives (s03's randomisation population)."""
    if not _ids(rrows):
        raise InputMismatch("RAND_ROWS_NOT_INTEGER_VECTOR")
    cam = {k: v for k, v in maps.items() if k.startswith("gradcam")}
    grid = {k: v for k, v in maps.items() if k.startswith("grid")}
    bad = {**_maps_bad(cam, len(rrows), CAM_SHAPE),
           **{f"grid_{k}": v for k, v in _maps_bad(grid, len(rrows), GRID_SHAPE).items()},
           "duplicate_ids": int(len(rrows) - len(np.unique(rrows))),
           "ids_out_of_range": int(((rrows < 0) | (rrows >= n)).sum()),
           "ids_not_heldout_core_positive": len(np.setdiff1d(rrows, expected_rows)),
           "heldout_core_positives_missing": len(np.setdiff1d(expected_rows, rrows))}
    if any(bad.values()):
        raise InputMismatch("RAND_MAPS_INVALID", bad)


def join_rand(rrows: np.ndarray, crow: np.ndarray, eligible_rows: set) -> list[tuple[int, int, int]]:
    """(position in the randomised maps, position in the trained maps, cohort row) for every eligible randomisation
    row. Each eligible randomisation row must join exactly once to a trained row and every eligible trained row must
    have a randomisation row; rows outside the eligible population (the defined exclusion) are skipped."""
    pos_of = {int(r): k for k, r in enumerate(crow)}
    if len(pos_of) != len(crow):
        raise InputMismatch("RAND_JOIN_MISMATCH", {"duplicate_trained_rows": int(len(crow) - len(pos_of))})
    pairs, seen = [], set()
    bad = {"duplicate_rand_rows": 0, "rand_rows_without_trained_row": 0, "eligible_trained_rows_without_rand_row": 0}
    for k, r in enumerate(rrows):
        r = int(r)
        if r in seen:
            bad["duplicate_rand_rows"] += 1
            continue
        seen.add(r)
        if r not in eligible_rows:
            continue
        if r not in pos_of:
            bad["rand_rows_without_trained_row"] += 1
            continue
        pairs.append((k, pos_of[r], r))
    bad["eligible_trained_rows_without_rand_row"] = len({r for r in pos_of if r in eligible_rows} - seen)
    if any(bad.values()):
        raise InputMismatch("RAND_JOIN_MISMATCH", bad)
    return pairs


def load_npy(path: Path) -> np.ndarray:
    if not path.is_file():
        raise InputMismatch("REQUIRED_MAP_MISSING", {"name": path.name})
    return np.load(path)


# ----------------------------------------------------------------------------------------------- main
def run(cfg: dict, cells: list[str], ctx, log) -> dict:
    p = ensure_dirs(cfg)
    art = p["artifacts"]
    K = cfg["folds"]["n_outer"]
    if K != len(PA.FOLDS):
        raise InputMismatch("FOLD_COUNT", {"n_outer": K})
    ev = cfg["evaluation"]
    adm = PA.require_cells(ctx, cells)                      # every requested cell: all folds admitted + seal
    RT.verify_config_paths(cfg["paths"], json.loads(SUMMARY.read_text(encoding="utf-8")))   # train-only extract
    out = {"label": LABEL, "run_id": cfg["run_id"], "definition": DEFINITION, "cells": {"label": LABEL},
           "inventory": {"requested_cells": cells, "not_requested": [c for c in CELLS if c not in cells],
                         "admission": {c: a["reason"] for c, a in adm.items()}}}

    import s07_localization as L7  # imports torch; kept out of the test path
    from cxr_pilot import semantics as S
    from cxr_pilot.cohort import load_release

    coh = pd.read_parquet(art / cells[0] / "cohort" / "Y_cohort_padchest_gr_train.parquet")
    B = pd.read_parquet(art / cells[0] / "cohort" / "B_padchest_gr_train.parquet")
    if B["sample_id"].tolist() != coh["sample_id"].tolist():
        raise InputMismatch("B_Y_MISALIGNED")
    for c in cells[1:]:
        other = pd.read_parquet(art / c / "cohort" / "Y_cohort_padchest_gr_train.parquet", columns=["sample_id"])
        if other["sample_id"].tolist() != coh["sample_id"].tolist():
            raise InputMismatch("COHORT_COPIES_DIFFER")
    idx = pd.read_parquet(p["cache"] / "canvas_512_index.parquet")
    if idx["sample_id"].tolist() != coh["sample_id"].tolist():
        raise InputMismatch("CANVAS_INDEX_MISALIGNED")
    rel = load_release(cfg)
    ct = cfg["cohort"]["core_tokens"]
    n = len(coh)
    groups_all = coh["patient_id"].to_numpy()
    core_pos = coh["Y_pcgr_core"].to_numpy() == 1
    rect_cache: dict = {}

    def eligible(r: int):
        """Official core rectangles of an s07-population row, else None."""
        if r not in rect_cache:
            rects = None
            if coh.at[r, "Y_pcgr_core"] == 1 and B.at[r, "box_union_fraction__state"] == "OBSERVED":
                rects = S.core_rectangles(S.core_findings(rel.findings[coh.at[r, "sample_id"]], ct))
            rect_cache[r] = rects
        return rect_cache[r]

    def image_cols(r: int, cam, contrib) -> dict:
        info = idx.iloc[r].to_dict()
        boxes = eligible(r)
        ref = (B.at[r, "box_centroid_x__value"], B.at[r, "box_centroid_y__value"])
        nat = L7.cam_to_native(cam, info)
        mask = box_mask(*nat.shape, boxes)
        g = map_metrics(nat, block_sum(cam), info, boxes, ref, mask, L7.cam_summaries, L7.inside, True)
        row = {f"gradcam_{k}": v for k, v in g.items()}
        if contrib is not None:
            pos = np.maximum(np.asarray(contrib, dtype=np.float64), 0.0)
            q = map_metrics(grid_to_native(pos, info), pos, info, boxes, ref, mask, L7.cam_summaries, L7.inside, False)
            row.update({f"grid_{k}": v for k, v in q.items()})
        return row

    def baseline_cols(r: int) -> dict:
        info = idx.iloc[r].to_dict()
        boxes = eligible(r)
        ref = (B.at[r, "box_centroid_x__value"], B.at[r, "box_centroid_y__value"])
        uni = np.ones((int(info["canvas_h"]), int(info["canvas_w"])))
        u = map_metrics(uni, np.ones((N_GRID, N_GRID)), info, boxes, ref, box_mask(*uni.shape, boxes),
                        L7.cam_summaries, L7.inside, True)
        return {"baseline_centre_pixel_hit": float(L7.inside((0.5, 0.5), boxes)),
                **{f"baseline_uniform_supplementary_{k}": v for k, v in u.items() if k != "zero"}}

    for c in cells:
        cd = art / c
        is_grid = c in GRID_CELLS
        rows, recs, base, excluded_unboxed = [], [], [], 0
        rand = {v: {"rows": [], "trained": [], "rand": []} for v in VARIANTS}
        for f in range(K):
            fd = cd / f"fold{f}"
            held_rows = np.flatnonzero(coh[f"role_f{f}"].to_numpy() == "heldout")
            cams, crow = load_npy(fd / "gradcam_heldout.npy"), load_npy(fd / "gradcam_rows.npy")
            contr = load_npy(fd / "grid_contrib_heldout.npy") if is_grid else None
            validate_fold_maps(cams, crow, contr, held_rows, n)
            elig_rows = set()
            for k, r in enumerate(crow):
                r = int(r)
                if core_pos[r] and B.at[r, "box_union_fraction__state"] == "OBSERVED" and eligible(r) is None:
                    excluded_unboxed += 1
                if eligible(r) is None:
                    continue
                elig_rows.add(r)
                rows.append(r)
                recs.append(image_cols(r, cams[k], None if contr is None else contr[k]))
                base.append(baseline_cols(r))
            rrows = load_npy(fd / "rand_rows.npy")
            rmaps = {f"gradcam_{v}": load_npy(fd / f"gradcam_rand_{v}.npy") for v in VARIANTS}
            if is_grid:
                rmaps.update({f"grid_{v}": load_npy(fd / f"grid_contrib_rand_{v}.npy") for v in VARIANTS})
            validate_rand_maps(rrows, rmaps, held_rows[core_pos[held_rows]], n)
            pairs = join_rand(rrows, crow, elig_rows)
            for v in VARIANTS:
                rc, rg = rmaps[f"gradcam_{v}"], rmaps.get(f"grid_{v}")
                for k, t, r in pairs:
                    rand[v]["rows"].append(r)
                    rand[v]["trained"].append(image_cols(r, cams[t], None if contr is None else contr[t]))
                    rand[v]["rand"].append(image_cols(r, rc[k], None if rg is None else rg[k]))
        if not rows:
            out["cells"][c] = {"label": LABEL, "status": "NE", "reason": "no eligible image in the five folds",
                               "folds_used": list(range(K)), "n_excluded_core_finding_unboxed": int(excluded_unboxed)}
            continue
        df = pd.DataFrame(recs)
        bdf = pd.DataFrame(base)
        g = groups_all[np.asarray(rows)]
        bs = EV.PatientBootstrap(g, ev["n_boot"], ev["boot_seed"] + BOOT_OFFSET_MAIN)
        cell = {"label": LABEL, "folds_used": list(range(K)),
                "n_images": len(rows), "n_patients": len(np.unique(g)),
                "n_excluded_core_finding_unboxed": int(excluded_unboxed),
                "n_zero_maps": {k[:-5]: int(df[k].sum()) for k in df.columns if k.endswith("_zero")},
                "metrics": table(bs, {k: df[k].to_numpy() for k in df.columns if not k.endswith("_zero")}),
                "baseline_centre": table(bs, {k[len("baseline_centre_"):]: bdf[k].to_numpy() for k in bdf.columns
                                              if k.startswith("baseline_centre_")}),
                "baseline_uniform_supplementary": table(bs, {
                    k[len("baseline_uniform_supplementary_"):]: bdf[k].to_numpy() for k in bdf.columns
                    if k.startswith("baseline_uniform_supplementary_")})}
        if is_grid:
            cell["paired_grid_minus_gradcam"] = {
                "cell_hit_grid_minus_gradcam_pixel_hit": paired(bs, df["grid_cell_hit"], df["gradcam_pixel_hit"]),
                "cell_hit_grid_minus_gradcam_cell_hit": paired(bs, df["grid_cell_hit"], df["gradcam_cell_hit"]),
                "centroid_err_grid_minus_gradcam": paired(bs, df["grid_centroid_err"], df["gradcam_centroid_err"]),
                "mass_share_grid_minus_gradcam": paired(bs, df["grid_mass_share"], df["gradcam_mass_share"])}
        s07 = cd / PA.RAW_RESULTS / "localization_metrics.json"          # sealed raw s07 result of this cell
        cell["s07_hit_gradcam_argmax_crosscheck"] = read_json(s07).get("hit_gradcam_argmax")
        # ---- randomisation control
        rout = {"label": LABEL}
        for v in VARIANTS:
            if not rand[v]["rows"]:
                rout[v] = {"status": "NE", "reason": "no eligible held-out core positive"}
                continue
            tr, rd = pd.DataFrame(rand[v]["trained"]), pd.DataFrame(rand[v]["rand"])
            rg = groups_all[np.asarray(rand[v]["rows"])]
            rbs = EV.PatientBootstrap(rg, ev["n_boot"], ev["boot_seed"] + BOOT_OFFSET_RAND)
            keys = [k for k in tr.columns if not k.endswith("_zero")]
            rout[v] = {"n_images": len(rg), "n_patients": len(np.unique(rg)),
                       "n_zero_maps_randomised": {k[:-5]: int(rd[k].sum()) for k in rd.columns if k.endswith("_zero")},
                       "trained": table(rbs, {k: tr[k].to_numpy() for k in keys}),
                       "randomised": table(rbs, {k: rd[k].to_numpy() for k in keys}),
                       "change_trained_minus_randomised": {k: paired(rbs, tr[k], rd[k]) for k in keys}}
        cell["randomisation_control"] = rout
        out["cells"][c] = cell
        log.info("%s: %d images, %d patients", c, cell["n_images"], cell["n_patients"])
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--cells", nargs="+", required=True, choices=CELLS)
    ap.add_argument("--s03-config", default=str(Path(__file__).resolve().parents[1] / "configs" / "prelim01.yaml"))
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    p = ensure_dirs(cfg)
    log = get_logger("s13", p["artifacts"] / "s13.log")
    try:
        ctx = PA.build_context(a.s03_config)
        if ctx.paths["artifacts"].resolve() != p["artifacts"].resolve():
            raise PA.AdmissionError("ROOT_MISMATCH", "paths.artifacts differs from the s03 config")
        out = run(cfg, list(a.cells), ctx, log)
    except (PA.AdmissionError, InputMismatch, RT.ExtractError) as exc:
        diag = {"label": LABEL, "step": "s13_grid_vs_gradcam", "requested_cells": list(a.cells), "error": exc.code,
                "exception": type(exc).__name__, "counts": getattr(exc, "counts", {}),
                "inventory": getattr(exc, "inventory", None)}
        write_json(p["artifacts"] / "s13_admission_failed.json", diag)
        log.error("s13 stopped: %s %s", type(exc).__name__, exc.code)
        return EXIT_INPUTS
    PS.write_result(p["results"] / "grid_vs_gradcam.json", out)
    write_manifest(p["artifacts"] / "MANIFEST.s13.json", cfg, "s13_grid_vs_gradcam", inputs={},
                   outputs={"grid_vs_gradcam.json": sha256_file(p["results"] / "grid_vs_gradcam.json")},
                   extra={"label": LABEL, "requested_cells": list(a.cells)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
