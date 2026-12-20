"""Reference semantic table B for PadChest-GR training studies, driven by registry/semantic_registry.yaml.

Implements the state logic of SPECIFICATION.md 6.1-6.4 and 7.3-7.5 for blocks A-D. Every feature cell is
(value, state, evidence tier); values are NaN unless the state is OBSERVED. Pilot simplifications are listed in
pilot/NOTES.md (E2L negatives come from the pilot whitelist `pilot01-negwl-v0`; no per-cell provenance parquet).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import yaml

from . import geometry as G
from .cohort import positive_findings

OBS, UNC, NM, UNS, NLOC, NA, QCB, CONF = ("OBSERVED", "UNCERTAIN", "NOT_MENTIONED", "UNSUPPORTED",
                                          "NOT_LOCALIZABLE", "NOT_APPLICABLE", "QC_BLOCKED", "CONFLICT")
DEVICE_COLS = ["device_electrical", "device_central_venous_catheter", "device_endotracheal_tube", "device_nsg_tube"]
CORE_COMPONENTS = ["alveolar_pattern", "consolidation", "infiltrates"]


def load_registry(path) -> dict:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def features_by_family(reg: dict) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for f in reg["features"]:
        out.setdefault(f["family"], []).append(f)
    return out


class Cells:
    """Column-wise store of (value, state, evidence) cells."""

    def __init__(self, n: int, names: list[str]):
        self.n = n
        self.names = names
        self.value = {k: np.full(n, np.nan) for k in names}
        self.state = {k: np.full(n, NM, dtype=object) for k in names}
        self.evid = {k: np.full(n, None, dtype=object) for k in names}

    def set(self, i: int, name: str, value: Any, state: str, evid: str | None) -> None:
        self.state[name][i] = state
        self.evid[name][i] = evid
        self.value[name][i] = float(value) if state == OBS and value is not None else np.nan

    def frame(self) -> pd.DataFrame:
        cols = {}
        for k in self.names:
            cols[f"{k}__value"] = self.value[k]
            cols[f"{k}__state"] = self.state[k]
            cols[f"{k}__evidence"] = self.evid[k]
        return pd.DataFrame(cols)


def _negated(findings: list, name: str, whitelist: dict[str, list[str]]) -> bool:
    return any((not f.get("abnormal")) and name in whitelist.get(f.get("sentence_en", ""), []) for f in findings)


def build_block_a(cells: Cells, i: int, feats: list[dict], findings: list, is_normal: bool,
                  whitelist: dict[str, list[str]]) -> None:
    pos = positive_findings(findings)
    labels = {l for f in pos for l in f["labels"]}
    simple = [f for f in feats if f["name"] not in ("opacity_core", "support_devices_any")]
    for f in simple:
        name, toks = f["name"], f.get("pcgr_tokens") or []
        if not toks or str(f.get("transition_role", "")).startswith("excluded"):
            cells.set(i, name, None, UNS, "E5_UNSUPPORTED")
            continue
        present = bool(labels & set(toks))
        allow_e2l = "E2L_REPORT_LLM" in f["evidence_sources"]["padchest_gr"]
        neg = allow_e2l and _negated(findings, name, whitelist)
        if present and neg:
            cells.set(i, name, None, CONF, None)
        elif present:
            cells.set(i, name, 1, OBS, "E2_REPORT_REVIEWED")
        elif neg:
            cells.set(i, name, 0, OBS, "E2L_REPORT_LLM")
        elif is_normal:
            cells.set(i, name, 0, OBS, "E2N_NORMAL_STUDY")
        else:
            cells.set(i, name, None, NM, None)
    # opacity_core: union of the three components (SPECIFICATION.md 6.2)
    st = [cells.state[c][i] for c in CORE_COMPONENTS]
    va = [cells.value[c][i] for c in CORE_COMPONENTS]
    if CONF in st:
        cells.set(i, "opacity_core", None, CONF, None)
    elif any(s == OBS and v == 1 for s, v in zip(st, va)):
        cells.set(i, "opacity_core", 1, OBS, "E2_REPORT_REVIEWED")
    elif all(s == OBS and v == 0 for s, v in zip(st, va)):
        tiers = {cells.evid[c][i] for c in CORE_COMPONENTS}
        cells.set(i, "opacity_core", 0, OBS, "E2N_NORMAL_STUDY" if tiers == {"E2N_NORMAL_STUDY"} else "E2L_REPORT_LLM")
    else:
        cells.set(i, "opacity_core", None, NM, None)
    st = [cells.state[c][i] for c in DEVICE_COLS]
    va = [cells.value[c][i] for c in DEVICE_COLS]
    if any(s == OBS and v == 1 for s, v in zip(st, va)):
        cells.set(i, "support_devices_any", 1, OBS, "E2_REPORT_REVIEWED")
    elif all(s == OBS and v == 0 for s, v in zip(st, va)):
        cells.set(i, "support_devices_any", 0, OBS, "E2N_NORMAL_STUDY")
    else:
        cells.set(i, "support_devices_any", None, NM, None)


def core_findings(findings: list, core_tokens: list[str]) -> list:
    return [f for f in positive_findings(findings) if set(f["labels"]) & set(core_tokens)]


LOCATION_FAMILIES = {
    "side": ["core_left", "core_right"],
    "zone": ["core_zone_upper", "core_zone_middle", "core_zone_lower"],
    "hilar": ["core_zone_hilar"],
    "lobe": ["core_lobe_rul", "core_lobe_rml", "core_lobe_rll", "core_lobe_lul", "core_lobe_lll"],
    "descriptor": ["core_focal", "core_multifocal", "core_diffuse", "core_central", "core_peripheral"],
}


def build_block_b(cells: Cells, i: int, feats: list[dict], cf: list, y_core: int) -> None:
    by = {f["name"]: f for f in feats}
    derived = ("core_bilateral", "core_zone_count")
    if y_core == 0:
        for f in feats:
            cells.set(i, f["name"], None, NA, None)
        return
    locs = [set(f["locations"]) for f in cf]
    for fam, names in LOCATION_FAMILIES.items():
        toks = {n: set(by[n].get("pcgr_location_tokens") or []) for n in names}
        fam_tokens = set().union(*toks.values())
        for n in names:
            if not toks[n]:
                cells.set(i, n, None, UNS, "E5_UNSUPPORTED")
                continue
            if fam == "descriptor":            # explicit descriptors: presence only, absence is not a negative
                if any(l & toks[n] for l in locs):
                    cells.set(i, n, 1, OBS, "E2_REPORT_REVIEWED")
                else:
                    cells.set(i, n, None, NM, None)
                continue
            if fam == "hilar":                 # hilar membership is informative only if every finding is located
                fam_tokens = set().union(*[set(by[m].get("pcgr_location_tokens") or [])
                                           for m in LOCATION_FAMILIES["zone"] + LOCATION_FAMILIES["hilar"]
                                           + LOCATION_FAMILIES["lobe"]])
            if all(l & fam_tokens for l in locs):
                cells.set(i, n, int(any(l & toks[n] for l in locs)), OBS, "E2_REPORT_REVIEWED")
            else:
                cells.set(i, n, None, NM, None)
    if cells.state["core_left"][i] == OBS and cells.state["core_right"][i] == OBS:
        cells.set(i, "core_bilateral", int(cells.value["core_left"][i] == 1 and cells.value["core_right"][i] == 1),
                  OBS, "E2_REPORT_REVIEWED")
    else:
        cells.set(i, "core_bilateral", None, NM, None)
    z = LOCATION_FAMILIES["zone"]
    if all(cells.state[n][i] == OBS for n in z):
        cells.set(i, "core_zone_count", sum(cells.value[n][i] for n in z), OBS, "E2_REPORT_REVIEWED")
    else:
        cells.set(i, "core_zone_count", None, NM, None)
    assert all(n in by for n in derived)


def core_rectangles(cf: list) -> np.ndarray | None:
    """Official boxes of all positive core findings; None if any positive core finding is unboxed."""
    if any(not f.get("boxes") for f in cf):
        return None
    return np.asarray([b for f in cf for b in f["boxes"]], dtype=np.float64).reshape(-1, 4)


def build_block_c(cells: Cells, i: int, feats: list[dict], cf: list, y_core: int) -> np.ndarray | None:
    names = [f["name"] for f in feats]
    if y_core == 0:
        geo = G.box_geometry(np.zeros((0, 4)))
        for n in names:
            if n in ("box_centroid_x", "box_centroid_y"):
                cells.set(i, n, None, NA, None)
            else:
                cells.set(i, n, geo[n], OBS, "E3_BOX_GEOMETRY")
        return np.zeros((0, 4))
    rects = core_rectangles(cf)
    if rects is None:
        for n in names:
            cells.set(i, n, None, NLOC, None)
        return None
    geo = G.box_geometry(rects)
    for n in names:
        cells.set(i, n, geo[n], OBS, "E3_BOX_GEOMETRY")
    return rects


def build_block_d(cells: Cells, i: int, feats: list[dict], rects: np.ndarray | None, c_state: str,
                  mask: dict | None, img_hw: tuple[int, int], zone_thr: float, side_thr: float) -> dict:
    """Block D for one image; `mask` holds decoded boolean arrays or None. Returns mask metadata."""
    names = [f["name"] for f in feats]
    meta = {"mask_available": mask is not None, "mask_dice_rca_mean": np.nan, "mask_qc_pass": False,
            "qc_orientation_verified": False, "mask_ctr_proxy": np.nan, "mask_block_reason": None}
    if mask is None:
        meta["mask_block_reason"] = "MASK_MISSING"
    else:
        meta["mask_dice_rca_mean"] = mask["dice"]
        if (mask["height"], mask["width"]) != img_hw:
            meta["mask_block_reason"] = "MASK_DIMENSION_MISMATCH"
        elif mask["dice"] < 0.70:
            meta["mask_block_reason"] = "MASK_QC_FAIL"
        else:
            meta["mask_qc_pass"] = True
            ori = G.orientation_check(mask["left"], mask["right"], mask["heart"])
            meta["qc_orientation_verified"] = ori["verified"]
            meta["mask_ctr_proxy"] = G.ctr_proxy(mask["left"] | mask["right"], mask["heart"])
            if not ori["verified"]:
                meta["mask_block_reason"] = "ORIENTATION_UNVERIFIED"
    if not meta["mask_qc_pass"] or not meta["qc_orientation_verified"]:
        for n in names:
            cells.set(i, n, None, QCB, None)
        if meta["mask_qc_pass"]:           # mask-only quantity stays valid without the side contract
            lung = mask["left"] | mask["right"]
            cells.set(i, "mask_lung_area_fraction", lung.sum() / float(lung.size), OBS, "E3M_MASK_GEOMETRY")
        return meta
    H, W = img_hw
    u = G.rasterize(rects, H, W) if rects is not None else np.zeros((H, W), dtype=bool)
    geo = G.mask_geometry(u, mask["left"], mask["right"], mask["heart"], zone_thr, side_thr)
    for n in names:
        if n == "mask_lung_area_fraction":
            cells.set(i, n, geo[n], OBS, "E3M_MASK_GEOMETRY")
        elif c_state != OBS:                       # box-dependent cells follow the block-C prerequisite
            cells.set(i, n, None, c_state, None)
        elif not np.isfinite(geo[n]):
            cells.set(i, n, None, QCB, None)
        else:
            cells.set(i, n, geo[n], OBS, "E3M_MASK_GEOMETRY")
    return meta


_MASK_LOOKUP = None


def _init_mask_worker(parquet_path: str) -> None:
    global _MASK_LOOKUP
    from .chexmask import MaskLookup
    _MASK_LOOKUP = MaskLookup(pd.read_parquet(parquet_path))


def _mask_worker(args):
    image_id, rects, c_state, hw, feats, zthr, sthr = args
    cells = Cells(1, [f["name"] for f in feats])
    meta = build_block_d(cells, 0, feats, rects, c_state, _MASK_LOOKUP(image_id), hw, zthr, sthr)
    out = {n: (cells.value[n][0], cells.state[n][0], cells.evid[n][0]) for n in cells.names}
    return image_id, out, meta


def build_B(rel, cohort: pd.DataFrame, cfg: dict, reg: dict, mask_parquet: str,
            workers: int = 8, log=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (B, mask_meta). Blocks A-C are computed serially; block D in a process pool."""
    from multiprocessing import Pool
    fam = features_by_family(reg)
    names = [f["name"] for f in reg["features"]]
    cells = Cells(len(cohort), names)
    wl = cfg["negative_whitelist"]
    core_tokens = cfg["cohort"]["core_tokens"]
    dfeats = fam["mask_geometry"]
    zthr = next(f for f in dfeats if f["name"] == "mask_zone_count")["zone_threshold"]
    sthr = next(f for f in dfeats if f["name"] == "mask_box_side_left")["side_threshold"]
    jobs = []
    for i, r in enumerate(cohort.itertuples(index=False)):
        fnd = rel.findings[r.sample_id]
        build_block_a(cells, i, fam["finding_assertion"], fnd, bool(r.is_normal_study), wl)
        cf = core_findings(fnd, core_tokens)
        build_block_b(cells, i, fam["anatomy_location"], cf, int(r.Y_pcgr_core))
        rects = build_block_c(cells, i, fam["box_geometry"], cf, int(r.Y_pcgr_core))
        jobs.append((r.image_id, rects, cells.state["box_union_fraction"][i],
                     (int(r.image_height), int(r.image_width)), dfeats, zthr, sthr))
        for f in fam.get("reserved_unsupported", []):
            cells.set(i, f["name"], None, UNS, "E5_UNSUPPORTED")
    index = {img: i for i, img in enumerate(cohort["image_id"])}
    metas: list[dict] = [dict() for _ in jobs]
    with Pool(workers, initializer=_init_mask_worker, initargs=(mask_parquet,)) as pool:
        for k, (img, out, meta) in enumerate(pool.imap_unordered(_mask_worker, jobs, chunksize=8)):
            i = index[img]
            for n, (v, st, ev) in out.items():
                cells.set(i, n, v if st == OBS else None, st, ev)
            metas[i] = meta
            if log and (k + 1) % 500 == 0:
                log.info("block D: %d/%d", k + 1, len(jobs))
    B = pd.concat([cohort[["sample_id"]].reset_index(drop=True), cells.frame()], axis=1)
    meta = pd.concat([cohort[["sample_id"]].reset_index(drop=True), pd.DataFrame(metas)], axis=1)
    return B, meta


def state_summary(B: pd.DataFrame, reg: dict) -> list[dict]:
    rows = []
    for f in reg["features"]:
        n = f["name"]
        st = B[f"{n}__state"].value_counts().to_dict()
        v = B[f"{n}__value"]
        ev = B[f"{n}__evidence"].value_counts().to_dict()
        rows.append({"feature": n, "family": f["family"], "states": st, "evidence": ev,
                     "n_observed": int(v.notna().sum()),
                     "n_positive": int((v == 1).sum()) if f["dtype"] == "bool" else None,
                     "mean": float(v.mean()) if v.notna().any() else None,
                     "sd": float(v.std(ddof=1)) if v.notna().sum() > 1 else None})
    return rows
