#!/usr/bin/env python3
"""Step 7 (CPU): transition-based semantic localisation versus Grad-CAM saliency on held-out core-positive images
(SPECIFICATION.md RQ6, 8.5, 13.2). No threshold is tuned: Grad-CAM summaries are the mass centroid, the argmax
(pointing game) and mass shares, fixed before any held-out result was seen.

    docker compose run --rm -e CUDA_VISIBLE_DEVICES= cxr python pilot/steps/s07_localization.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from cxr_pilot import evaluate as EV, semantics as S  # noqa: E402
from cxr_pilot.common import ensure_dirs, get_logger, load_config, sha256_file, write_json, write_manifest  # noqa: E402
from cxr_pilot.cohort import Release, load_release  # noqa: E402


BANDS = ["box_band_top_fraction", "box_band_middle_fraction", "box_band_bottom_fraction"]


def cam_to_native(cam: np.ndarray, info: dict, size: int = 512) -> np.ndarray:
    """Upsample a 16x16 Grad-CAM map to the canvas and crop the image region (letterbox removed)."""
    t = torch.from_numpy(cam[None, None].astype(np.float32))
    up = torch.nn.functional.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)[0, 0].numpy()
    y0, x0 = int(info["pad_y"]), int(info["pad_x"])
    return np.clip(up[y0:y0 + int(info["canvas_h"]), x0:x0 + int(info["canvas_w"])], 0, None)


def cam_summaries(m: np.ndarray) -> dict:
    h, w = m.shape
    ys, xs = (np.arange(h) + 0.5) / h, (np.arange(w) + 0.5) / w
    tot = m.sum()
    if tot <= 0:
        return {"cx": np.nan, "cy": np.nan, "argmax": (np.nan, np.nan), "left_mass": np.nan, "right_mass": np.nan,
                "band_shares": [np.nan] * 3}
    cx = float((m.sum(0) * xs).sum() / tot); cy = float((m.sum(1) * ys).sum() / tot)
    iy, ix = np.unravel_index(np.argmax(m), m.shape)
    colmass = m.sum(0)
    # standard frontal display: image right = patient left
    left = float(colmass[xs > 0.5].sum() / tot); right = float(colmass[xs <= 0.5].sum() / tot)
    rowmass = m.sum(1)
    shares = [float(rowmass[(ys >= a) & (ys < b)].sum() / tot) for a, b in ((0, 1 / 3), (1 / 3, 2 / 3), (2 / 3, 1.01))]
    return {"cx": cx, "cy": cy, "argmax": (float(xs[ix]), float(ys[iy])), "left_mass": left, "right_mass": right,
            "band_shares": shares}


def inside(pt, rects) -> bool:
    x, y = pt
    return bool(any(r[0] <= x <= r[2] and r[1] <= y <= r[3] for r in rects))


def main() -> None:
    cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else None)
    p = ensure_dirs(cfg)
    log = get_logger("s07", p["artifacts"] / "s07.log")
    coh = pd.read_parquet(p["artifacts"] / "cohort" / "Y_cohort_padchest_gr_train.parquet")
    B = pd.read_parquet(p["artifacts"] / "cohort" / "B_padchest_gr_train.parquet")
    idx = pd.read_parquet(p["cache"] / "canvas_512_index.parquet")
    names = json.loads((p["results"] / "transition_metrics.json").read_text(encoding="utf-8"))["targets"]
    P = EV.assemble_oof(cfg, coh, "P_ridge")
    Pm = EV.assemble_oof(cfg, coh, "P_mean")
    rel: Release = load_release(cfg)
    core_tokens = cfg["cohort"]["core_tokens"]
    K = cfg["folds"]["n_outer"]
    rows = []
    for f in range(K):
        fd = p["artifacts"] / f"fold{f}"
        cams, crow = np.load(fd / "gradcam_heldout.npy"), np.load(fd / "gradcam_rows.npy")
        for cam, r in zip(cams, crow):
            if coh.at[r, "Y_pcgr_core"] != 1 or B.at[r, "box_union_fraction__state"] != "OBSERVED":
                continue
            sid = coh.at[r, "sample_id"]
            rects = S.core_rectangles(S.core_findings(rel.findings[sid], core_tokens))
            m = cam_to_native(cam, idx.iloc[r].to_dict())
            cs = cam_summaries(m)
            ref = (B.at[r, "box_centroid_x__value"], B.at[r, "box_centroid_y__value"])
            tr = (P[r, names.index("box_centroid_x")], P[r, names.index("box_centroid_y")])
            mb = (Pm[r, names.index("box_centroid_x")], Pm[r, names.index("box_centroid_y")])
            refb = np.asarray([B.at[r, f"{b}__value"] for b in BANDS]); refb = refb / refb.sum()
            trb = np.clip(np.asarray([P[r, names.index(b)] for b in BANDS]), 0, None)
            trb = trb / trb.sum() if trb.sum() > 0 else np.full(3, np.nan)
            row = {"row": int(r), "fold": f, "patient_id": coh.at[r, "patient_id"],
                   "err_centroid_transition": float(np.hypot(tr[0] - ref[0], tr[1] - ref[1])),
                   "err_centroid_mean": float(np.hypot(mb[0] - ref[0], mb[1] - ref[1])),
                   "err_centroid_gradcam": float(np.hypot(cs["cx"] - ref[0], cs["cy"] - ref[1])),
                   "hit_gradcam_argmax": inside(cs["argmax"], rects),
                   "hit_gradcam_centroid": inside((cs["cx"], cs["cy"]), rects),
                   "hit_transition_centroid": inside(tr, rects),
                   "tv_bands_transition": float(0.5 * np.abs(trb - refb).sum()),
                   "tv_bands_gradcam": float(0.5 * np.abs(np.asarray(cs["band_shares"]) - refb).sum()),
                   "dominant_band_ref": int(np.argmax(refb)),
                   "dominant_band_transition": int(np.nanargmax(trb)) if np.isfinite(trb).all() else -1,
                   "dominant_band_gradcam": int(np.argmax(cs["band_shares"])),
                   "gradcam_left_mass": cs["left_mass"], "gradcam_right_mass": cs["right_mass"]}
            for side in ("left", "right"):
                row[f"ref_core_{side}"] = B.at[r, f"core_{side}__value"]
                row[f"ref_mask_{side}"] = B.at[r, f"mask_box_side_{side}__value"]
                row[f"tr_core_{side}"] = P[r, names.index(f"core_{side}")]
                row[f"tr_mask_{side}"] = P[r, names.index(f"mask_box_side_{side}")]
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_parquet(p["artifacts"] / "localization_rows.parquet", index=False)
    groups = df["patient_id"].to_numpy()
    bs = EV.PatientBootstrap(groups, cfg["evaluation"]["n_boot"], cfg["evaluation"]["boot_seed"] + 7)
    allr = np.ones(len(df), dtype=bool)
    res = {"n_images": len(df), "n_patients": int(df["patient_id"].nunique())}

    def pw(col, rows=allr):
        v = df[col].to_numpy(dtype=np.float64)
        ok = rows & np.isfinite(v)
        pt, rp = bs.pw_mean(np.nan_to_num(v), ok)
        lo, hi, nv = EV.ci(rp)
        return {"mean": pt, "ci": [lo, hi], "n": int(ok.sum())}, rp

    for col in ("err_centroid_transition", "err_centroid_mean", "err_centroid_gradcam", "hit_gradcam_argmax",
                "hit_gradcam_centroid", "hit_transition_centroid", "tv_bands_transition", "tv_bands_gradcam"):
        res[col], _ = pw(col)
    _, r_t = pw("err_centroid_transition"); _, r_g = pw("err_centroid_gradcam"); _, r_m = pw("err_centroid_mean")
    res["diff_centroid_gradcam_minus_transition"] = {"ci": list(EV.ci(r_g - r_t)[:2]),
                                                     "p": EV.boot_pvalue(r_g - r_t)}
    res["diff_centroid_mean_minus_transition"] = {"ci": list(EV.ci(r_m - r_t)[:2]), "p": EV.boot_pvalue(r_m - r_t)}
    _, t1 = pw("tv_bands_transition"); _, t2 = pw("tv_bands_gradcam")
    ok = np.isfinite(df["tv_bands_transition"]) & np.isfinite(df["tv_bands_gradcam"])
    res["diff_tv_gradcam_minus_transition"] = {"ci": list(EV.ci(t2 - t1)[:2]), "p": EV.boot_pvalue(t2 - t1)}
    res["dominant_band_agreement"] = {
        "transition": float((df["dominant_band_transition"] == df["dominant_band_ref"]).mean()),
        "gradcam": float((df["dominant_band_gradcam"] == df["dominant_band_ref"]).mean())}
    # laterality: label-derived (E2) and mask-assigned (E3M) references among boxed core positives
    lat = {}
    for ref in ("core", "mask"):
        for side in ("left", "right"):
            y = df[f"ref_{ref}_{side}"].to_numpy(dtype=np.float64)
            ok = np.isfinite(y)
            if ok.sum() < 10 or len(np.unique(y[ok])) < 2:
                lat[f"{ref}_{side}"] = {"status": "NE", "n": int(ok.sum())}
                continue
            s_tr = df[f"tr_{ref}_{side}"].to_numpy(dtype=np.float64)
            s_gc = df[f"gradcam_{side}_mass"].to_numpy(dtype=np.float64)
            ok &= np.isfinite(s_tr) & np.isfinite(s_gc)
            a_tr, a_gc = EV.auroc(y[ok], s_tr[ok]), EV.auroc(y[ok], s_gc[ok])
            rep_tr = EV.boot_stat(bs, ok, lambda ix: EV.auroc(y[ix], s_tr[ix]))
            rep_gc = EV.boot_stat(bs, ok, lambda ix: EV.auroc(y[ix], s_gc[ix]))
            lat[f"{ref}_{side}"] = {"n": int(ok.sum()), "n_pos": int(y[ok].sum()),
                                   "auroc_transition": a_tr, "auroc_transition_ci": list(EV.ci(rep_tr)[:2]),
                                   "auroc_gradcam": a_gc, "auroc_gradcam_ci": list(EV.ci(rep_gc)[:2]),
                                   "diff_transition_minus_gradcam_ci": list(EV.ci(rep_tr - rep_gc)[:2]),
                                   "p_diff": EV.boot_pvalue(rep_tr - rep_gc)}
    res["laterality"] = lat
    # agreement of the two laterality references where both exist (label-derived versus mask-assigned side)
    agree = {}
    for side in ("left", "right"):
        a, b = df[f"ref_core_{side}"], df[f"ref_mask_{side}"]
        ok = a.notna() & b.notna()
        agree[side] = {"n": int(ok.sum()), "agreement": float((a[ok] == b[ok]).mean()) if ok.any() else None}
    res["reference_side_agreement"] = agree
    write_json(p["results"] / "localization_metrics.json", res)
    log.info("localisation: %s", {k: v for k, v in res.items() if k != "laterality"})
    write_manifest(p["artifacts"] / "MANIFEST.s07.json", cfg, "s07_localization",
                   inputs={f"gradcam_fold{f}": sha256_file(p["artifacts"] / f"fold{f}" / "gradcam_heldout.npy") for f in range(K)},
                   outputs={"localization_metrics.json": sha256_file(p["results"] / "localization_metrics.json")})


if __name__ == "__main__":
    main()
