"""C0 of the preliminary 2x2 run (PI FINAL 20261118-1137 item 1): rebuild the train cohort and every canvas from
source with the reviewed pilot 01 code, then verify the rebuilt inputs. Torch-free; called by
``pilot/steps/s00_prelim_verify.py``, which adds the trunk and cell checks and writes the C0 receipt.

Order of reads (the seal):

(a) the train-only extract (``release_trainonly``): the master table's ``StudyID`` and ``split`` columns are read
    first and every non-train row is dropped before any label, finding or pixel is parsed; the grounded-report JSON
    is split by a byte-level scanner and only train records are decoded; the projection table is read for train
    ImageIDs only. Written once to ``paths.release_train`` (also read by C3), or verified and reused.
(c) ``cohort.load_release`` reads only that verified extract, then ``add_labels`` (pilot 01 code, unchanged).
(d) the pre-decode gate, over ALL rows, before any PNG is opened (no header read either): row and patient counts,
    the pinned ordered sample-ID hash, train-only split, every image_id a plain PNG basename equal to its sample_id
    minus the pilot prefix, every path contained in ``paths.images`` (not absolute, no "..", not a symlink, resolving
    inside the folder, a regular file), heads and named label totals against the tracked pilot 01 summary. Any
    failure stops here: nothing is decoded.
    Then the PNG headers, ``assign_folds``, the CheXmask join (b: ``read_chexmask_trainonly`` reads the ImageID
    column first and then only train rows; ``chexmask.extract_subset`` runs on that train-only text), ``build_B``
    with the registry snapshot. The cohort checks (folds, roles) must pass before the canvases are built.
(e) every canvas with ``imaging.build_cache`` (pilot 01 code, unchanged).
(f) verification of the rebuilt inputs (all checks); (g) the comparison with the pilot 01 cohort and cache and with
    the Git-tracked cohort summary (information only, never a pass/fail condition).

s01/s02's ``main()`` write to fixed config paths (``paths.results`` is the Git-tracked pilot/results/pilot01 on a
read-only workspace) and use 8 workers and the whole CheXmask CSV, so their building blocks are called instead; only
the aggregate summary dictionary of s01 is restated (``cohort_summary``).

Outputs (staged under ``<name>.partial`` and renamed into place when complete):
    paths.cohort: Y_cohort_padchest_gr_train.parquet, B_padchest_gr_train.parquet, heads.json, cohort_summary.json,
                  MANIFEST.s01.json (same shape as pilot 01's: ``outputs`` = the parquet files)
    paths.cache:  canvas_512.npy, canvas_512_index.parquet, chexmask_padchest_train.parquet, MANIFEST.s02.json
A rerun reuses complete outputs whose manifests verify; any other existing state stops (C0_OUTPUTS_INCONSISTENT)
and nothing outside a ``.partial`` staging folder is ever removed. Every value returned is aggregate: no identifier
and no path. Errors carry fixed codes and exception classes only.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import release_trainonly as RT
from .cohort import slug
from .common import (
    PILOT,
    assert_train_only,
    hash_ids,
    load_config,
    read_json,
    sha256_file,
    write_json,
    write_manifest,
)

SAMPLE_ID_PREFIX = "padchest_gr/"   # pilot01.yaml cohort.sample_id_prefix; cohort.py: sample_id = prefix + ImageID
IMAGE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\.png")
RECIPE_SECTIONS = ("cohort", "folds", "imaging", "negative_whitelist_version", "negative_whitelist")
COHORT_Y = "Y_cohort_padchest_gr_train.parquet"
COHORT_B = "B_padchest_gr_train.parquet"
HEADS = "heads.json"
SUMMARY = "cohort_summary.json"
COHORT_MANIFEST = "MANIFEST.s01.json"
CANVAS = "canvas_512.npy"
INDEX = "canvas_512_index.parquet"
CHEXMASK = "chexmask_padchest_train.parquet"
CACHE_MANIFEST = "MANIFEST.s02.json"
MAX_WORKERS = 4


class RebuildStop(RuntimeError):
    """Stop with a fixed code; the message never holds a path or an identifier."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def all_ok(v) -> bool:
    if isinstance(v, dict):
        return bool(v) and all(all_ok(x) for x in v.values())
    return v is True


# ----------------------------------------------------------------------------------------------- image containment
def image_binding_ok(sample_ids: list, image_ids: list) -> bool:
    """Every image_id is a plain PNG basename (no separator, no '..', not absolute) and equals its sample_id without the
    pilot prefix, so the pinned ordered sample-ID hash also pins the list of images that may be opened."""
    if len(sample_ids) != len(image_ids) or not sample_ids:
        return False
    for s, i in zip(sample_ids, image_ids, strict=True):
        if not (isinstance(s, str) and isinstance(i, str) and IMAGE_NAME.fullmatch(i) and ".." not in i
                and s == SAMPLE_ID_PREFIX + i):
            return False
    return True


def contained_png(root: Path, name: str) -> Path:
    """The PNG path directly inside root. Raises (fixed message, no path) when the name is not a plain PNG basename,
    the file is a symlink, or it resolves outside root."""
    if not isinstance(name, str) or not IMAGE_NAME.fullmatch(name) or ".." in name:
        raise PermissionError("image name refused")
    f = root / name
    if f.is_symlink() or f.resolve().parent != root.resolve():
        raise PermissionError("image path not contained")
    return f


def paths_contained(root: Path, names: list) -> tuple[bool, int]:
    """(all contained regular files, number refused). Only names and file-system metadata are read; nothing is
    opened."""
    if not root.is_dir() or not names:
        return False, len(names)
    refused = 0
    for n in names:
        try:
            if not contained_png(root, n).is_file():
                refused += 1
        except OSError:
            refused += 1
    return refused == 0, refused


# ----------------------------------------------------------------------------------------------- cohort checks
def heads_match(heads: list, tracked_aux: list) -> bool:
    return (isinstance(heads, list) and heads == ["Y_pcgr_core", *tracked_aux]
            and len(set(heads)) == len(heads) and len(heads) > 1)


def fold_structure(coh: pd.DataFrame, n_folds: int = 5) -> dict:
    """Held-out patient sets disjoint and covering every patient; one role per patient within each fold."""
    held = [set(coh.loc[coh[f"role_f{k}"] == "heldout", "patient_id"]) for k in range(n_folds)]
    disjoint = all(not (held[i] & held[j]) for i in range(n_folds) for j in range(i + 1, n_folds))
    covers = set().union(*held) == set(coh["patient_id"])
    one_role = all(int(coh.groupby("patient_id")[f"role_f{k}"].nunique().max()) == 1 for k in range(n_folds))
    return {"heldout_disjoint": disjoint, "heldout_covers_all_patients": covers, "one_role_per_patient": one_role}


def role_counts_match(coh: pd.DataFrame, tracked: list[dict]) -> bool:
    for r in tracked:
        m = coh[f"role_f{r['fold']}"] == r["role"]
        if int(m.sum()) != r["studies"] or int(coh.loc[m, "patient_id"].nunique()) != r["patients"]:
            return False
    return bool(tracked)


def label_totals_match(coh: pd.DataFrame, heads: list[str], tracked: dict) -> dict:
    """Totals per named column. Auxiliary counts are matched by head name: the tracked group names are mapped with the
    producer's slug (cohort.add_labels: Y_aux_<slug(group)>), with exact key coverage and no slug collision."""
    comps = tracked["core_components"]
    expected: dict[str, list[int]] = {}
    for g, n in tracked["aux_heads"].items():
        expected.setdefault(f"Y_aux_{slug(g)}", []).append(int(n))
    aux = heads[1:]
    aux_ok = (bool(aux) and len(set(aux)) == len(aux) and all(len(v) == 1 for v in expected.values())
              and set(expected) == set(aux)
              and all(int(np.nansum(coh[h].to_numpy(dtype=float))) == expected[h][0] for h in aux))
    return {"core_positive": int(coh["Y_pcgr_core"].sum()) == tracked["core_positive"],
            "components": all(int(coh[k].sum()) == v for k, v in comps.items()) and bool(comps),
            "normal_studies": int(coh["is_normal_study"].sum()) == tracked["normal_studies"],
            "aux_heads": aux_ok}


def canvas_payload(mm: np.ndarray, chunk: int = 64) -> dict:
    h = hashlib.sha256()
    finite, lo, hi = True, np.inf, -np.inf
    for i in range(0, mm.shape[0], chunk):
        block = np.ascontiguousarray(mm[i:i + chunk])
        h.update(block.tobytes())
        finite = finite and bool(np.isfinite(block).all())
        lo, hi = min(lo, float(block.min())), max(hi, float(block.max()))
    return {"sha256": h.hexdigest(), "finite": finite, "in_unit_range": finite and lo >= 0.0 and hi <= 1.0}


def identity_checks(coh: pd.DataFrame, cfg: dict, tracked: dict, images: Path) -> dict:
    """Counts, pinned ordered-ID hash, train-only split, image binding and containment (no file is opened)."""
    pins = cfg["pilot01_inputs"]
    ids, imgs = coh["sample_id"].tolist(), coh["image_id"].tolist()
    binding = image_binding_ok(ids, imgs)
    return {"cohort_rows": len(coh) == pins["n_rows"] == tracked["n_train_studies"],
            "cohort_patients": int(coh["patient_id"].nunique()) == tracked["n_train_patients"],
            "cohort_ordered_id": hash_ids(ids) == pins["ordered_id_sha256"] == tracked["ordered_id_sha256"],
            "cohort_split_train_only": bool((coh["split"] == "train").all()),
            "image_ids_bound_to_sample_ids": binding,
            "image_paths_contained": binding and paths_contained(images, imgs)[0]}


def pre_decode_gate(coh: pd.DataFrame, heads_full: list[str], cfg: dict, tracked: dict, images: Path) -> dict:
    """(d) Every check that must pass before the first PNG is opened, over all rows."""
    g = identity_checks(coh, cfg, tracked, images)
    g["heads_equal_tracked"] = heads_match(heads_full, tracked["heads"])
    g["label_totals_equal_tracked"] = (label_totals_match(coh, heads_full, tracked)
                                       if all(h in coh.columns for h in heads_full) else False)
    return g


def recipe_matches(cfg: dict, pilot_cfg: dict) -> bool:
    """The recipe sections of the run config equal pilot01.yaml's (the reviewed pilot 01 recipe, unchanged)."""
    return all(k in cfg and k in pilot_cfg and cfg[k] == pilot_cfg[k] for k in RECIPE_SECTIONS)


# ----------------------------------------------------------------------------------------------- outputs
def cohort_summary(coh: pd.DataFrame, B: pd.DataFrame, reg: dict, heads: list[str], aux_counts: dict,
                   counts: list[dict], sealed_counts: dict) -> dict:
    """The aggregate summary dictionary of s01_build_cohort.main (restated; s01 writes it to a fixed path)."""
    from . import semantics as S
    return {
        "n_train_studies": len(coh), "n_train_patients": int(coh["patient_id"].nunique()),
        "sealed_split_study_counts": sealed_counts,
        "core_positive": int(coh["Y_pcgr_core"].sum()),
        "core_components": {c: int(coh[c].sum()) for c in coh.columns if c.startswith("Y_comp_")},
        "normal_studies": int(coh["is_normal_study"].sum()),
        "aux_heads": aux_counts,
        "projection": coh["projection"].value_counts().to_dict(),
        "sex": coh["sex"].value_counts(dropna=False).astype(int).to_dict(),
        "age_median": float(coh["age_years"].median()), "age_iqr": [float(coh["age_years"].quantile(.25)),
                                                                     float(coh["age_years"].quantile(.75))],
        "mask": {"available": int(coh["mask_available"].sum()), "qc_pass": int(coh["mask_qc_pass"].sum()),
                 "orientation_verified": int(coh["qc_orientation_verified"].sum()),
                 "block_reasons": coh["mask_block_reason"].value_counts(dropna=False).astype(int).to_dict()},
        "fold_counts": counts,
        "features": S.state_summary(B, reg),
        "ordered_id_sha256": hash_ids(coh["sample_id"]),
        "heads": heads,
    }


def _stage(final: Path) -> Path:
    stage = final.with_name(final.name + ".partial")
    if stage.exists():
        shutil.rmtree(stage)                 # only this module's own staging folder
    stage.mkdir(parents=True)
    return stage


def manifests_verify(coh_dir: Path, cache_dir: Path) -> bool:
    """Complete outputs of an earlier run: both manifests readable, the exact file sets, every digest equal."""
    try:
        m1, m2 = read_json(coh_dir / COHORT_MANIFEST), read_json(cache_dir / CACHE_MANIFEST)
        if set(m1["outputs"]) != {COHORT_Y, COHORT_B} or set(m2["outputs"]) != {INDEX, CHEXMASK}:
            return False
        files = {**{coh_dir / n: h for n, h in m1["outputs"].items()}, coh_dir / HEADS: m1["heads_json_sha256"],
                 coh_dir / SUMMARY: m1["summary_sha256"], **{cache_dir / n: h for n, h in m2["outputs"].items()}}
        return (cache_dir / CANVAS).is_file() and all(f.is_file() and sha256_file(f) == h for f, h in files.items())
    except (OSError, ValueError, KeyError, TypeError):
        return False


def outputs_state(coh_dir: Path, cache_dir: Path) -> str:
    have = (coh_dir.exists(), cache_dir.exists())
    if not any(have):
        return "absent"
    if all(have) and manifests_verify(coh_dir, cache_dir):
        return "complete"
    raise RebuildStop("C0_OUTPUTS_INCONSISTENT")


def extract_train(cfg: dict, p: dict, tracked: dict, tracked_sha: str) -> tuple[dict, bool]:
    """(a) The train-only extract at paths.release_train: verified and reused if present, else written (as s14)."""
    out = p["release_train"]
    if out.exists():
        return RT.verify_extract(out, tracked), True
    ex = RT.extract_release(p["master_table"], p["release_json"], p["projection"])
    RT.check_against_summary(ex.split_study_counts, ex.counts, tracked)       # before anything is written
    RT.write_extract(ex, out, extra={"cohort_summary_sha256": tracked_sha,
                                     "label": "preliminary, single seed, development-stage"})
    return RT.verify_extract(out, tracked), False


def build(cfg: dict, p: dict, tracked: dict, ext_man: dict, workers: int, log, checks: dict, rec: dict) -> None:
    """(b)-(e): the cohort and every canvas, with the pilot 01 building blocks; publishes paths.cohort and
    paths.cache only when complete."""
    from . import chexmask, imaging
    from . import cohort as C
    from . import semantics as S
    t0 = time.time()
    rcfg = copy.deepcopy(cfg)
    rcfg["paths"].update(RT.extract_paths(p["release_train"]))
    RT.verify_config_paths(rcfg["paths"], tracked)        # load_release reads only the verified train-only extract
    rel = C.load_release(rcfg)
    coh, heads = C.add_labels(rel, rcfg)
    aux_counts = dict(coh.attrs["aux_head_counts"])
    heads_full = ["Y_pcgr_core", *heads]
    checks["pre_decode_gate"] = pre_decode_gate(coh, heads_full, cfg, tracked, p["images"])
    if not all_ok(checks["pre_decode_gate"]):
        raise RebuildStop("PRE_DECODE_GATE_FAILED")          # no PNG opened, no header read
    log.info("C0: pre-decode gate passed for %d train studies", len(coh))
    hdr = [imaging.png_header(contained_png(p["images"], img)) for img in coh["image_id"]]
    coh = pd.concat([coh, pd.DataFrame(hdr)], axis=1)
    rec["png_modes"] = {str(k): int(v) for k, v in coh["png_mode"].value_counts().items()}
    coh = C.assign_folds(coh, rcfg)
    assert_train_only(coh["split"])
    counts = C.fold_counts(coh, rcfg["folds"]["n_outer"])
    t1 = time.time()

    coh_stage, cache_stage = _stage(p["cohort"]), _stage(p["cache"])
    train_ids = set(coh["image_id"])
    cm_text = RT.read_chexmask_trainonly(p["chexmask_csv"], train_ids)
    cm_csv = cache_stage / "chexmask_train_rows.csv"
    RT.write_csv_atomic(cm_text, cm_csv)
    del cm_text
    mask_parquet = cache_stage / CHEXMASK
    cm = chexmask.extract_subset(cm_csv, train_ids, mask_parquet, log)
    cm_csv.unlink()
    rec["chexmask_train_records"] = len(cm)
    del cm
    t2 = time.time()

    reg = S.load_registry(p["registry"])
    B, mmeta = S.build_B(rel, coh, rcfg, reg, str(mask_parquet), workers=workers, log=log)
    coh = coh.merge(mmeta, on="sample_id", how="left")
    if B["sample_id"].tolist() != coh["sample_id"].tolist():
        raise RebuildStop("B_ROW_ALIGNMENT")
    coh.to_parquet(coh_stage / COHORT_Y, index=False)
    B.to_parquet(coh_stage / COHORT_B, index=False)
    sealed = {k: int(v) for k, v in ext_man["split_study_counts"].items() if k != RT.TRAIN}
    write_json(coh_stage / SUMMARY, cohort_summary(coh, B, reg, heads, aux_counts, counts, sealed))
    write_json(coh_stage / HEADS, {"heads": heads_full, "counts": aux_counts})
    checks["cohort_before_canvases"] = {"folds": fold_structure(coh, rcfg["folds"]["n_outer"]),
                                        "role_counts_equal_tracked": role_counts_match(coh, tracked["fold_counts"])}
    if not all_ok(checks["cohort_before_canvases"]):
        raise RebuildStop("COHORT_CHECK_FAILED")             # no canvas built
    t3 = time.time()

    icfg = cfg["imaging"]
    infos = imaging.build_cache([str(contained_png(p["images"], i)) for i in coh["image_id"]], cache_stage / CANVAS,
                                icfg["canvas"], tuple(icfg["percentiles"]), workers=workers, log=log)
    df = pd.concat([coh[["sample_id", "image_id", "image_width", "image_height"]], pd.DataFrame(infos)], axis=1)
    df.to_parquet(cache_stage / INDEX, index=False)
    n_bad = int((~df["qc_decode_ok"]).sum())
    rec["decode_failures"] = n_bad
    payload = canvas_payload(np.load(cache_stage / CANVAS, mmap_mode="r"))["sha256"]
    t4 = time.time()

    ext_inputs = {k: ext_man["files"][v]["sha256"] for k, v in RT.CONFIG_KEYS.items()}
    write_manifest(cache_stage / CACHE_MANIFEST, rcfg, "s00_prelim_verify C0 rebuild (s02 recipe)",
                   inputs={"ordered_id_sha256": hash_ids(coh["sample_id"])},
                   outputs={INDEX: sha256_file(cache_stage / INDEX), CHEXMASK: sha256_file(mask_parquet)},
                   extra={"n": len(df), "n_decode_failures": n_bad, "canvas_payload_sha256": payload})
    write_manifest(coh_stage / COHORT_MANIFEST, rcfg, "s00_prelim_verify C0 rebuild (s01 recipe)",
                   inputs={**ext_inputs, "registry": sha256_file(p["registry"])},
                   outputs={f.name: sha256_file(f) for f in sorted(coh_stage.glob("*.parquet"))},
                   extra={"ordered_id_sha256": hash_ids(coh["sample_id"]),
                          "heads_json_sha256": sha256_file(coh_stage / HEADS),
                          "summary_sha256": sha256_file(coh_stage / SUMMARY),
                          "release_train_manifest_sha256": sha256_file(p["release_train"] / RT.MANIFEST)})
    os.replace(coh_stage, p["cohort"])
    os.replace(cache_stage, p["cache"])
    rec["seconds"] = {"labels_headers_folds": round(t1 - t0, 1), "chexmask": round(t2 - t1, 1),
                      "table_B": round(t3 - t2, 1), "canvases": round(t4 - t3, 1)}
    log.info("C0: cohort and %d canvases rebuilt (%d decode failures)", len(df), n_bad)


def verify_rebuilt(cfg: dict, p: dict, tracked: dict) -> tuple[dict, dict, list]:
    """(f) Checks of the rebuilt inputs; returns (checks, recorded inputs, heads)."""
    coh_dir, cache_dir = p["cohort"], p["cache"]
    checks: dict[str, object] = {}
    man = read_json(coh_dir / COHORT_MANIFEST)
    checks["cohort_manifest_outputs"] = {n: sha256_file(coh_dir / n) == h for n, h in man["outputs"].items()}
    checks["cohort_manifest_has_Y_and_B"] = set(man["outputs"]) == {COHORT_Y, COHORT_B}
    checks["heads_json_equals_manifest"] = sha256_file(coh_dir / HEADS) == man["heads_json_sha256"]
    checks["registry_snapshot"] = sha256_file(p["registry"]) == man["inputs"]["registry"]
    ext = read_json(p["release_train"] / RT.MANIFEST)
    checks["cohort_built_from_release_train"] = all(man["inputs"][k] == ext["files"][v]["sha256"]
                                                    for k, v in RT.CONFIG_KEYS.items())
    coh = pd.read_parquet(coh_dir / COHORT_Y)
    checks.update(identity_checks(coh, cfg, tracked, p["images"]))
    heads = read_json(coh_dir / HEADS)["heads"]
    checks["heads_equal_tracked"] = heads_match(heads, tracked["heads"])
    checks["heads_in_cohort"] = all(h in coh.columns for h in heads)
    checks["folds"] = fold_structure(coh, cfg["folds"]["n_outer"])
    checks["role_counts_equal_tracked"] = role_counts_match(coh, tracked["fold_counts"])
    checks["label_totals_equal_tracked"] = label_totals_match(coh, heads, tracked)
    B = pd.read_parquet(coh_dir / COHORT_B, columns=["sample_id"])
    checks["B_rows_aligned"] = B["sample_id"].tolist() == coh["sample_id"].tolist()
    man2 = read_json(cache_dir / CACHE_MANIFEST)
    checks["canvas_index_equals_manifest"] = sha256_file(cache_dir / INDEX) == man2["outputs"][INDEX]
    checks["chexmask_subset_equals_manifest"] = sha256_file(cache_dir / CHEXMASK) == man2["outputs"][CHEXMASK]
    idx = pd.read_parquet(cache_dir / INDEX)
    checks["canvas_order_equals_cohort"] = idx["sample_id"].tolist() == coh["sample_id"].tolist()
    checks["canvas_decode_all_ok"] = bool(idx["qc_decode_ok"].all())
    size = int(cfg["imaging"]["canvas"])
    mm = np.load(cache_dir / CANVAS, mmap_mode="r")
    checks["canvas_memmap_shape"] = tuple(mm.shape) == (len(coh), size, size) and mm.dtype == np.float32
    pay = canvas_payload(mm)
    checks["canvas_finite"], checks["canvas_in_unit_range"] = pay["finite"], pay["in_unit_range"]
    checks["canvas_payload_equals_manifest"] = pay["sha256"] == man2["canvas_payload_sha256"]
    inputs = {"cohort_Y": sha256_file(coh_dir / COHORT_Y), "cohort_B": sha256_file(coh_dir / COHORT_B),
              "heads_json": sha256_file(coh_dir / HEADS), "canvas_index": sha256_file(cache_dir / INDEX),
              "canvas_payload": pay["sha256"]}
    return checks, inputs, heads


# ----------------------------------------------------------------------------------------------- information only
def _info(fn):
    try:
        return fn()
    except Exception as exc:  # noqa: BLE001 - information only; class name, never the message
        return f"error class {type(exc).__name__}"


def _canvas_compare(a_path: Path, b_path: Path, chunk: int = 64) -> dict:
    a, b = np.load(a_path, mmap_mode="r"), np.load(b_path, mmap_mode="r")
    if a.shape != b.shape:
        return {"shape_equal": False}
    ha, hb, worst = hashlib.sha256(), hashlib.sha256(), 0.0
    for i in range(0, a.shape[0], chunk):
        x, y = np.ascontiguousarray(a[i:i + chunk]), np.ascontiguousarray(b[i:i + chunk])
        ha.update(x.tobytes())
        hb.update(y.tobytes())
        worst = max(worst, float(np.abs(x.astype(np.float64) - y.astype(np.float64)).max()))
    return {"shape_equal": True, "payload_sha256_equal": ha.hexdigest() == hb.hexdigest(), "max_abs_diff": worst}


def compare_pilot01(p: dict) -> dict:
    """(g) Rebuilt versus pilot 01 cohort and cache: equality booleans, counts and the max abs canvas difference."""
    pc, pk, rc, rk = p["pilot01_cohort"], p["pilot01_cache"], p["cohort"], p["cache"]
    same = {n: _info(lambda a=a, b=b: sha256_file(a) == sha256_file(b)) for n, (a, b) in {
        "cohort_Y": (pc / COHORT_Y, rc / COHORT_Y), "cohort_B": (pc / COHORT_B, rc / COHORT_B),
        "heads_json": (pc / HEADS, rc / HEADS), "canvas_index": (pk / INDEX, rk / INDEX),
        "chexmask_subset": (pk / CHEXMASK, rk / CHEXMASK)}.items()}

    def frames() -> dict:
        py, ry = pd.read_parquet(pc / COHORT_Y), pd.read_parquet(rc / COHORT_Y)
        pb, rb = pd.read_parquet(pc / COHORT_B), pd.read_parquet(rc / COHORT_B)
        return {"n_rows_pilot01": len(py), "n_rows_rebuilt": len(ry),
                "ordered_id_sha256_equal": hash_ids(py["sample_id"]) == hash_ids(ry["sample_id"]),
                "cohort_Y_columns_equal": list(py.columns) == list(ry.columns), "cohort_Y_frame_equal": py.equals(ry),
                "cohort_B_columns_equal": list(pb.columns) == list(rb.columns), "cohort_B_frame_equal": pb.equals(rb)}

    return {"sha256_equal": same, "tables": _info(frames), "canvas": _info(lambda: _canvas_compare(pk / CANVAS,
                                                                                                    rk / CANVAS))}


def compare_summary(p: dict, tracked: dict) -> dict:
    """(g) The rebuilt aggregate summary versus the Git-tracked pilot 01 cohort_summary.json, key by key."""
    def run() -> dict:
        new = json.loads((p["cohort"] / SUMMARY).read_text(encoding="utf-8"))
        return {k: (k in new and k in tracked and new[k] == tracked[k]) for k in sorted(set(new) | set(tracked))}
    return _info(run)


# ----------------------------------------------------------------------------------------------- C0
def run_c0(cfg: dict, tracked: dict, tracked_sha: str, workers: int, log,
           pilot_cfg: dict | None = None) -> tuple[dict, dict, list | None]:
    """Rebuild (when needed), verify and compare. Returns (checks, recorded, heads or None). Never raises."""
    checks: dict[str, object] = {}
    rec: dict[str, object] = {"rebuild": {}}
    heads = None
    try:
        if not 1 <= int(workers) <= MAX_WORKERS:
            raise RebuildStop("WORKERS_OUT_OF_RANGE")
        p = {k: Path(v) for k, v in cfg["paths"].items()}
        checks["recipe_equals_pilot01"] = recipe_matches(cfg, pilot_cfg or load_config(PILOT / "configs" /
                                                                                       "pilot01.yaml"))
        if not checks["recipe_equals_pilot01"]:
            raise RebuildStop("RECIPE_DIFFERS")
        state = outputs_state(p["cohort"], p["cache"])
        ext_man, reused_ext = extract_train(cfg, p, tracked, tracked_sha)
        checks["release_train_verified"] = True
        rec["release_train"] = {"reused": reused_ext, "counts": ext_man["counts"],
                                "split_study_counts": ext_man["split_study_counts"],
                                "manifest_sha256": sha256_file(p["release_train"] / RT.MANIFEST)}
        rec["rebuild"]["reused_outputs"] = state == "complete"
        rec["rebuild"]["workers"] = int(workers)
        if state == "absent":
            build(cfg, p, tracked, ext_man, int(workers), log, checks, rec["rebuild"])
        else:
            log.info("C0: complete rebuilt outputs found; reused after their manifests verified")
        v_checks, rec["inputs"], heads = verify_rebuilt(cfg, p, tracked)
        checks.update(v_checks)
        rec["pilot01_comparison_information_only"] = compare_pilot01(p)
        rec["tracked_summary_comparison_information_only"] = compare_summary(p, tracked)
    except RebuildStop as exc:
        checks["c0_stop"] = f"stop {exc.code}"
        heads = None
    except RT.ExtractError as exc:
        checks["c0_stop"] = f"stop {exc.code} (ExtractError)"
        heads = None
    except Exception as exc:  # noqa: BLE001 - fixed code and class only
        checks["c0_stop"] = f"error class {type(exc).__name__}"
        heads = None
    return checks, rec, heads
