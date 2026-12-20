#!/usr/bin/env python3
"""Step 7b (CPU): numeric Grad-CAM diagnostics on held-out boxed core positives (aggregates only, no images shown).

Checks where the saliency mass of the core head lies: coarse 4x4 mass map, argmax positions, mass near the image
border, mass inside the CheXmask lungs versus the lung-area share expected for a spatially uniform map, and the
pointing game with swapped axes (an implementation check).

    docker compose run --rm -e CUDA_VISIBLE_DEVICES= cxr python pilot/steps/s07b_gradcam_diagnostics.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from cxr_pilot import semantics as S  # noqa: E402
from cxr_pilot.chexmask import MaskLookup  # noqa: E402
from cxr_pilot.common import ensure_dirs, get_logger, load_config, write_json  # noqa: E402
from cxr_pilot.cohort import load_release  # noqa: E402
from s07_localization import cam_to_native  # noqa: E402


def main() -> None:
    cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else None)
    p = ensure_dirs(cfg)
    log = get_logger("s07b", p["artifacts"] / "s07b.log")
    coh = pd.read_parquet(p["artifacts"] / "cohort" / "Y_cohort_padchest_gr_train.parquet")
    B = pd.read_parquet(p["artifacts"] / "cohort" / "B_padchest_gr_train.parquet")
    idx = pd.read_parquet(p["cache"] / "canvas_512_index.parquet")
    masks = MaskLookup(pd.read_parquet(p["cache"] / "chexmask_padchest_train.parquet"))
    rel = load_release(cfg)
    grid = np.zeros((4, 4)); n = 0
    border, lung_share, lung_area, hits, hits_swap, hits_rand = [], [], [], [], [], []
    arg_xy = []
    top_q, dev_flag = [], []
    devv = B["support_devices_any__value"].to_numpy()
    rng = np.random.default_rng(0)
    for f in range(cfg["folds"]["n_outer"]):
        fd = p["artifacts"] / f"fold{f}"
        cams, rows = np.load(fd / "gradcam_heldout.npy"), np.load(fd / "gradcam_rows.npy")
        for cam, r in zip(cams, rows):
            if coh.at[r, "Y_pcgr_core"] != 1 or B.at[r, "box_union_fraction__state"] != "OBSERVED":
                continue
            m = cam_to_native(cam, idx.iloc[r].to_dict())
            tot = m.sum()
            if tot <= 0:
                continue
            h, w = m.shape
            n += 1
            for i in range(4):
                for j in range(4):
                    grid[i, j] += m[i * h // 4:(i + 1) * h // 4, j * w // 4:(j + 1) * w // 4].sum() / tot
            bw = max(1, int(0.05 * min(h, w)))
            inner = m[bw:h - bw, bw:w - bw].sum()
            border.append(1 - inner / tot)
            iy, ix = np.unravel_index(np.argmax(m), m.shape)
            ax, ay = (ix + 0.5) / w, (iy + 0.5) / h
            arg_xy.append((ax, ay))
            top_q.append(float(m[: h // 4].sum() / tot)); dev_flag.append(bool(devv[r] == 1))
            rects = S.core_rectangles(S.core_findings(rel.findings[coh.at[r, "sample_id"]], cfg["cohort"]["core_tokens"]))
            inside = lambda x, y: any(q[0] <= x <= q[2] and q[1] <= y <= q[3] for q in rects)
            hits.append(inside(ax, ay)); hits_swap.append(inside(ay, ax))
            hits_rand.append(np.mean([inside(*rng.random(2)) for _ in range(200)]))
            mk = masks(coh.at[r, "image_id"])
            if mk is not None and mk["dice"] >= 0.70:
                lung = mk["left"] | mk["right"]
                import torch
                lm = torch.nn.functional.interpolate(torch.from_numpy(lung[None, None].astype(np.float32)),
                                                     size=(h, w), mode="nearest")[0, 0].numpy() > 0.5
                lung_share.append(float(m[lm].sum() / tot)); lung_area.append(float(lm.mean()))
    arg = np.asarray(arg_xy)
    res = {"n_images": n, "mass_grid_4x4_rows_top_to_bottom": (grid / n).round(4).tolist(),
           "border_5pct_mass_share": {"mean": float(np.mean(border)), "median": float(np.median(border))},
           "border_5pct_area_share": float(1 - 0.9 * 0.9),
           "argmax_x_quartiles": np.quantile(arg[:, 0], [0.1, 0.25, 0.5, 0.75, 0.9]).round(3).tolist(),
           "argmax_y_quartiles": np.quantile(arg[:, 1], [0.1, 0.25, 0.5, 0.75, 0.9]).round(3).tolist(),
           "argmax_within_5pct_of_border": float(np.mean((arg < 0.05) | (arg > 0.95)).__float__()),
           "pointing_hit": float(np.mean(hits)), "pointing_hit_axes_swapped": float(np.mean(hits_swap)),
           "pointing_hit_uniform_random_point": float(np.mean(hits_rand)),
           "lung_mass_share": {"n": len(lung_share), "mean": float(np.mean(lung_share)), "median": float(np.median(lung_share))},
           "lung_area_share_expected_if_uniform": float(np.mean(lung_area))}
    tq, dv = np.asarray(top_q), np.asarray(dev_flag)
    from cxr_pilot import evaluate as EV
    res["top_quarter_mass_by_device"] = {"with_device": {"n": int(dv.sum()), "median": float(np.median(tq[dv])) if dv.any() else None},
                                        "without_device": {"n": int((~dv).sum()), "median": float(np.median(tq[~dv])) if (~dv).any() else None},
                                        "auroc_top_mass_for_device": EV.auroc(dv.astype(int), tq)}
    write_json(p["results"] / "gradcam_diagnostics.json", res)
    log.info("%s", res)


if __name__ == "__main__":
    main()
