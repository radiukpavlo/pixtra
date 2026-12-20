#!/usr/bin/env python3
"""Step 11 (CPU): six per-case audit traces for the paper (post hoc illustration; config `visual_cases`).

No radiograph is loaded, rendered or viewed. For six held-out patients chosen by a frozen, outcome-independent rule
(salted hash within six case roles), the step exports the released core boxes, the reference and reconstructed
geometry, the Grad-CAM summaries and a coarse normalised Grad-CAM grid, the classifier output and the actual rule
routes of the original and the gate-replay rulebooks. Public output: results/pilot01/visual_cases.json (no
identifiers). The private row mapping stays in the artifacts volume.

    docker compose run --rm -e CUDA_VISIBLE_DEVICES= cxr python pilot/steps/s11_case_traces.py
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from cxr_pilot import chexmask as CM, evaluate as EV, semantics as S  # noqa: E402
from cxr_pilot.cohort import load_release  # noqa: E402
from cxr_pilot.common import ensure_dirs, load_config, read_json, sha256_file, write_json, write_manifest  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s07_localization import cam_summaries, cam_to_native  # noqa: E402

BANDS = ["box_band_top_fraction", "box_band_middle_fraction", "box_band_bottom_fraction"]
BOOKS = ("primary_shared_geometry", "internal_rich")


def val(B, n, r):
    st = B.at[r, f"{n}__state"]
    v = B.at[r, f"{n}__value"]
    return {"state": st, "value": (None if not np.isfinite(v) else float(v)) if st == "OBSERVED" else None,
            "evidence": B.at[r, f"{n}__evidence"] if f"{n}__evidence" in B.columns else None}


def route_of(p, f, sub, book, row):
    """Actual route of `row` in `book` of fold f (sub = semtra or the gate-replay folder)."""
    fd = p["artifacts"] / f"fold{f}" / sub
    rj = read_json(fd / "routes.json")
    if book not in rj:
        return {"route": "RULEBOOK_EMPTY", "reason": "NO_ELIGIBLE_ANTECEDENT"}
    rows, routes, _ = rj[book]
    r = routes[rows.index(int(row))]
    out = {"route": r["route"], "consequent": r.get("accepted_consequent"), "reason": r.get("reason"),
           "n_fired": r.get("n_fired")}
    if r.get("fired_rule_ids"):
        rules = {x["rule_id"]: x for x in read_json(fd / "semtra_fold.json")["books"][book]["rules"]}
        out["rules"] = [{"antecedents": rules[i]["antecedents_text"], "consequent": rules[i]["consequent"],
                         "tier": rules[i]["tier"], "gate_wilson_lower": rules[i].get("validation_wilson_lower"),
                         "gate_matched_patients": rules[i].get("validation_matched_n_patients"),
                         "gate_faithful": rules[i].get("validation_faithful_n"),
                         "fit_matched": rules[i].get("n_objects_matched")} for i in r["fired_rule_ids"] if i in rules]
    return out


def mask_grid(m: np.ndarray, long_side: int) -> list:
    """Block-mean downsampling of a binary mask to about `long_side` cells on the long side (threshold 0.5)."""
    h, w = m.shape
    gh, gw = (long_side, max(1, round(long_side * w / h))) if h >= w else (max(1, round(long_side * h / w)), long_side)
    g = np.asarray([[m[int(i * h / gh):int((i + 1) * h / gh), int(j * w / gw):int((j + 1) * w / gw)].mean()
                     for j in range(gw)] for i in range(gh)])
    return (g >= 0.5).astype(int).tolist()


def main() -> None:
    cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else None)
    p = ensure_dirs(cfg)
    vc = cfg["visual_cases"]
    coh = pd.read_parquet(p["artifacts"] / "cohort" / "Y_cohort_padchest_gr_train.parquet")
    B = pd.read_parquet(p["artifacts"] / "cohort" / "B_padchest_gr_train.parquet")
    idx = pd.read_parquet(p["cache"] / "canvas_512_index.parquet")
    names = read_json(p["results"] / "transition_metrics.json")["targets"]
    P = EV.assemble_oof(cfg, coh, "P_ridge"); Pm = EV.assemble_oof(cfg, coh, "P_mean")
    K = cfg["folds"]["n_outer"]
    rsub = cfg["gate_replay"]["outputs"]["fold_subdir"]
    fold_of = np.full(len(coh), -1); pc = np.full(len(coh), np.nan); dm = np.full(len(coh), -1); tmod = {}
    orig_route = {}
    for f in range(K):
        h = coh[f"role_f{f}"].to_numpy() == "heldout"
        fold_of[h] = f
        pr = np.load(p["artifacts"] / f"fold{f}" / "probs.npy")[:, 0]
        tmod[f] = read_json(p["artifacts"] / f"fold{f}" / "calibration.json")["t_model"]
        pc[h] = pr[h]; dm[h] = (pr[h] >= tmod[f]).astype(int)
        rows, routes, _ = read_json(p["artifacts"] / f"fold{f}" / "semtra" / "routes.json")["primary_shared_geometry"]
        for i, r in zip(rows, routes):
            orig_route[int(i)] = (r["route"], r.get("accepted_consequent"))
    anchor = coh["is_anchor"].to_numpy() & (fold_of >= 0)
    y = coh["Y_pcgr_core"].to_numpy()
    st = {n: B[f"{n}__state"].to_numpy() for n in ("box_union_fraction", "opacity_core", "core_left", "core_right",
                                                  "core_bilateral", "support_devices_any")}
    vv = {n: B[f"{n}__value"].to_numpy() for n in st}
    boxed = st["box_union_fraction"] == "OBSERVED"
    obs = {n: st[n] == "OBSERVED" for n in st}
    acc0 = np.asarray([orig_route.get(i, (None, None)) == ("EXACT_ACCEPT", 0) for i in range(len(coh))])
    roles = {
        "E": [(y == 1) & (st["box_union_fraction"] == "NOT_LOCALIZABLE"),
              (y == 1) & ~obs["core_left"] & ~obs["core_right"]],
        "F": [(dm == 1) & acc0],
        "C": [(y == 1) & boxed & obs["core_bilateral"] & (vv["core_bilateral"] == 1)],
        "D": [(y == 0) & (st["opacity_core"] == "NOT_MENTIONED") & obs["support_devices_any"] & (vv["support_devices_any"] == 1),
              (y == 0) & (st["opacity_core"] == "NOT_MENTIONED")],
        "B": [(y == 1) & boxed & obs["core_left"] & obs["core_right"] &
              ((vv["core_left"] == 1) ^ (vv["core_right"] == 1)) & ~(obs["core_bilateral"] & (vv["core_bilateral"] == 1))],
        "A": [obs["opacity_core"] & (vv["opacity_core"] == 0) & (y == 0) & (dm == 0) & acc0],
    }
    key = np.asarray([hashlib.sha256(f"{vc['salt']}|{s}".encode()).hexdigest() for s in coh["sample_id"]])
    taken, chosen = set(), {}
    for role in vc["order"]:
        for level, cond in enumerate(roles[role]):
            elig = cond & anchor & ~coh["patient_id"].isin(taken).to_numpy()
            if elig.any():
                r = int(np.flatnonzero(elig)[np.argmin(key[elig])])
                chosen[role] = {"row": r, "fallback_level": level, "eligible_patients": int(len(np.unique(coh["patient_id"][elig])))}
                taken.add(coh.at[r, "patient_id"])
                break
        else:
            chosen[role] = None
    rel = load_release(cfg)
    ct = cfg["cohort"]["core_tokens"]
    masks = CM.MaskLookup(pd.read_parquet(p["cache"] / "chexmask_padchest_train.parquet"))
    xs, ys = names.index("box_centroid_x"), names.index("box_centroid_y")
    cases, private = [], {}
    for role in vc["order"]:
        c = chosen[role]
        if c is None:
            cases.append({"role": role, "definition": vc["roles"][role], "status": "EMPTY_STRATUM"})
            continue
        r, f = c["row"], int(fold_of[c["row"]])
        info = idx.iloc[r].to_dict()
        cams, crow = np.load(p["artifacts"] / f"fold{f}" / "gradcam_heldout.npy"), np.load(p["artifacts"] / f"fold{f}" / "gradcam_rows.npy")
        m = cam_to_native(cams[int(np.flatnonzero(crow == r)[0])], info)
        cs = cam_summaries(m)
        hh, ww = m.shape
        L = vc["gradcam_grid_long_side"]
        gh, gw = (L, max(1, round(L * ww / hh))) if hh >= ww else (max(1, round(L * hh / ww)), L)
        grid = np.asarray([[m[int(i * hh / gh):int((i + 1) * hh / gh), int(j * ww / gw):int((j + 1) * ww / gw)].mean()
                            for j in range(gw)] for i in range(gh)])
        grid = grid / grid.max() if grid.max() > 0 else grid
        cf = S.core_findings(rel.findings[coh.at[r, "sample_id"]], ct)
        rects = S.core_rectangles(cf) if cf else None
        refc = [val(B, "box_centroid_x", r)["value"], val(B, "box_centroid_y", r)["value"]]
        refb = [val(B, b, r)["value"] for b in BANDS]
        trb = np.clip([P[r, names.index(b)] for b in BANDS], 0, None)
        case = {
            "role": role, "definition": vc["roles"][role], "fallback_level": c["fallback_level"],
            "eligible_patients": c["eligible_patients"], "fold": f,
            "frame_aspect_h_over_w": float(info["canvas_h"]) / float(info["canvas_w"]),
            "projection": coh.at[r, "projection"],
            "y_core": int(y[r]), "core_labels": sorted({t for x in cf for t in x.get("labels", []) if t in ct}) if cf else [],
            "opacity_core": val(B, "opacity_core", r), "support_devices_any": val(B, "support_devices_any", r),
            "side": {s: val(B, f"core_{s}", r) for s in ("left", "right", "bilateral")},
            "boxes": None if rects is None else np.round(rects, 4).tolist(),
            "box_state": st["box_union_fraction"][r],
            "ref_centroid": refc if None not in refc else None,
            "ref_union": val(B, "box_union_fraction", r)["value"],
            "ref_bands": refb if None not in refb else None,
            "transition": {"centroid": [float(P[r, xs]), float(P[r, ys])], "union": float(P[r, names.index("box_union_fraction")]),
                           "bands_raw": [float(v) for v in trb],
                           "core_left": float(P[r, names.index("core_left")]), "core_right": float(P[r, names.index("core_right")]),
                           "opacity_core_score": float(P[r, names.index("opacity_core")])},
            "mean_centroid": [float(Pm[r, xs]), float(Pm[r, ys])],
            "gradcam": {"centroid": [cs["cx"], cs["cy"]], "argmax": list(cs["argmax"]), "bands": cs["band_shares"],
                        "left_mass": cs["left_mass"], "grid": np.round(grid, 3).tolist()},
            "p_core": float(pc[r]), "t_model": float(tmod[f]), "d_model": int(dm[r]),
            "outlines": None,
            "routes": {f"{tag}:{book}": route_of(p, f, sub, book, r)
                       for tag, sub in (("original", "semtra"), ("gate_replay", rsub)) for book in BOOKS},
        }
        mk = masks(coh.at[r, "image_id"])
        if mk is not None and mk["dice"] >= 0.70:     # CheXmask (CC BY 4.0), quality-gated as in the registry
            case["outlines"] = {"source": "CheXmask lung and heart masks (CC BY 4.0), downsampled",
                                "dice_rca": mk["dice"],
                                **{k: mask_grid(mk[k], vc.get("mask_grid_long_side", 64)) for k in ("left", "right", "heart")}}
        cases.append(case)
        private[role] = {"row": r, "sample_id": coh.at[r, "sample_id"], "patient_id": coh.at[r, "patient_id"], "fold": f}
    out = {"note": ("post hoc illustration; six distinct held-out patients; no pixels; coordinates are fractions of the "
                    "native image frame (x to the image right = patient left, y downwards); Grad-CAM grid normalised to "
                    "its own maximum"), "selection": {k: vc[k] for k in ("salt", "order")}, "cases": cases}
    write_json(p["results"] / "visual_cases.json", out)
    write_json(p["artifacts"] / "visual_cases_private.json", private)
    write_manifest(p["artifacts"] / "MANIFEST.s11.json", cfg, "s11_case_traces", inputs={},
                   outputs={"visual_cases.json": sha256_file(p["results"] / "visual_cases.json")})
    for c in cases:
        print(c["role"], c.get("eligible_patients"), c.get("fallback_level"), c.get("y_core"), c.get("d_model"),
              c.get("box_state"), {k: v["route"] for k, v in c.get("routes", {}).items()})


if __name__ == "__main__":
    main()
