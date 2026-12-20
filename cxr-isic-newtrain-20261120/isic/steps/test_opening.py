#!/usr/bin/env python3
"""ISIC single test opening (design plan section 10 stage 9; sections 8-9 test estimates; section 11 variants).

Admission, metadata only (no test file is listed, hashed or opened): no TEST_OPENING record exists; the analysis
decisions payload loads and matches the code; the freeze receipt verifies (``sealing.verify_freeze``: the validation
pass COMPLETED record binds it; its own hash; the current config and code equal the frozen ones; every frozen file,
checkpoint, train-analysis output, the figure-selection record and the payload re-hash); the FULL 24-fit completion
verifier (all four cells, whatever ``--cells`` says) returns exactly the 24 study fit keys and equals the frozen set
hash for hash (review H1); ``--cells`` is exactly the four configured cells, each once, and the frozen cells are the
same four; the current settings and analysis decisions payload equal the frozen ones (M3). Then
``TEST_OPENING_STARTED.json`` is written atomically and exclusively, BEFORE the first test file access (a listing
included). Inside the same run:

1. the twelve archives verify against the download receipt and the pinned identities; the four TEST files are
   extracted (``extract_test``) and the guarded test cache is built (``sealing.build_test_cache``);
2. the test duplicate audit: label-free D4 hashes of test against train and validation (same threshold); an image id
   in two splits stops; links are counted, never acted on; the clean subset excludes test images linked to train;
3. inference of every cell (variants; A and maps of the full-train model, identity view) and the randomisation
   control of the full-train model on the test melanoma positives (decision A11: the procedure of the cross-fitted
   train control; head, then head + last stage; seed 1017; one repeat; identity view);
4. every test estimate of sections 8-9, on the full official test split (primary) and the clean subset: Q1 rho_ISIC
   and its RMSE analogue with the frozen full-train transition and fit means, Q2 delta rho per backbone, presence
   decoding, Q3 localisation of the full-train model with the randomisation change, Q5 classification and
   calibration per variant with the variant's frozen validation temperature and threshold, and the full-train
   rulebook's fidelity, coverage, the D36-style criteria 1-3 (label "descriptive; validation reused; not
   certification"; an NE lower bound is criterion 2 NOT MET, A10) and the CART, 1R and majority baselines. A degenerate
   estimate is NE, never a stop (A9); a subset without rows gives structured NE results with n_images 0 and the reason
   (review M4), and the full-split results still publish;
5. aggregates only (``<results>/test_opening/TEST_RESULTS.json``); every seed 1 output is written at this point;
6. seeds 2-3 (PI FINAL 20261119-1642 B; ``sensitivity_test``): the sensitivity freeze is admitted with the seed 1
   freeze, before STARTED (``validation_pass.verify_sensitivity_freeze``: bound by the validation COMPLETED record,
   own hash, every bound file re-hashed); after step 5, each seed 2-3 full-train model it evaluated is inferred on
   test and estimated on the same subsets and bootstraps (classification and calibration with its own frozen
   temperatures and thresholds, test localisation with the randomisation control, the full-train rulebook); a fit
   reported as not run keeps that status; a non-integrity failure of one seed/cell is recorded as
   ``evaluation_failed`` (class name only; integrator 20261119-233710Z ruling L1) and the opening goes on, while
   integrity errors still stop. Class SENSITIVITY, never primary: ``TEST_SENSITIVITY_SEEDS.json``. Nothing of seed
   1 is read for or changed by this step;
7. ``TEST_OPENING_COMPLETED.json`` (binding both results files and the sensitivity freeze).

A STARTED record without COMPLETED refuses every rerun (STOP: a rerun needs a written integrator decision with a
deviation row). There is never a second opening.

Exploratory, not pre-registered.

    python isic/steps/test_opening.py --config isic/configs/isic2017.yaml --run-config isic/configs/isic2017_run.yaml
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import zipfile
from pathlib import Path

ISIC = Path(__file__).resolve().parents[1]
REPO = ISIC.parent
for _p in (str(REPO / "src"), str(ISIC), str(ISIC / "steps"), str(ISIC / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import download_isic2017 as DL
import fit as FIT
import numpy as np
import torch
import validation_pass as VP
import yaml
from isic2017 import adapter as AD
from isic2017 import analysis as AN
from isic2017 import cache as C
from isic2017 import infer as INF
from isic2017 import sealing as SE
from isic2017 import train as T
from isic2017 import transition as TR
from isic2017.common import atomic_write_json, code_sha256, file_sha256, get_logger

RESULTS = "TEST_RESULTS.json"
SENSITIVITY_RESULTS = "TEST_SENSITIVITY_SEEDS.json"
SUBSETS = ("full_split", "clean_subset")
BASELINES = ("cart", "one_r", "majority")
CRITERION_2 = "2_balanced_fidelity_lower_bound_ge_0.70"


def extract_test(items: list[dict], raw: Path, extracted: Path, layout: dict) -> None:
    """The TEST counterpart of ``download_isic2017.extract`` (which never opens a test item): the same layout and
    the same member safety checks; called only after the STARTED record."""
    for it in items:
        if it["split"] != "test":
            continue
        src = raw / it["name"]
        if it["kind"] == "part3":
            dest = extracted / "test" / layout["part3"]
            if dest.exists():
                raise DL.DownloadStop(f"{dest} exists")
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)
            continue
        dest = extracted / "test" / layout[it["kind"]]
        if dest.exists():
            raise DL.DownloadStop(f"{dest} exists; extraction never merges into an existing folder")
        DL.zip_listing(src)                                     # refuses unsafe names before anything is written
        dest.mkdir(parents=True)
        with zipfile.ZipFile(src) as z:
            for info in z.infolist():
                target = (dest / info.filename).resolve()
                if dest.resolve() not in target.parents and target != dest.resolve():
                    raise DL.DownloadStop(f"{it['name']}: member escapes the target folder")
                z.extract(info, dest)


def duplicate_audit(cfg: dict, train: dict, val: dict, test: dict) -> tuple[dict, np.ndarray]:
    """Label-free test audit (design plan 4): D4 hash links of test against train and validation; an image id in two
    splits stops the study. Returns the aggregate counts and the clean-subset mask (no link to train)."""
    if set(test["ids"]) & (set(train["ids"]) | set(val["ids"])):
        raise SE.SealStop("an image id is present in two official splits: the study stops (design plan 4)")
    thr = int(cfg["grouping"]["max_hamming"])
    bits = {k: np.load(d["dhash"]) for k, d in (("train", train), ("validation", val), ("test", test))}
    out = {"max_hamming": thr, "policy": cfg["grouping"]["cross_split_audit"]["policy"]}
    linked_train = set()
    for other, d in (("train", train), ("validation", val)):
        links = AD.cross_split_links(list(d["ids"]), bits[other], list(test["ids"]), bits["test"], thr)
        lt = {b for _, b, _ in links}
        out[f"test_{other}"] = {"n_pairs": len(links), "n_linked_test_images": len(lt),
                                f"n_linked_{other}_images": len({a for a, _, _ in links})}
        if other == "train":
            linked_train = lt
    clean = ~np.isin(test["ids"], sorted(linked_train))
    out["n_test_images"], out["n_clean_subset"] = int(test["n"]), int(clean.sum())
    return out, clean


def cell_context(cfg: dict, cell: str, entry: dict, train: dict, test: dict, inf: dict, st: dict) -> dict:
    """The frozen payloads of one cell (each verified against the freeze receipt) applied to its test inference."""
    fz = SE.frozen_dir(cfg) / cell
    rec = AN.load_decision_record(fz / "decision_record.json", entry["decision_record_sha256"])
    if rec.get("analysis_decisions_sha256") != st["analysis_decisions_sha256"]:
        raise SE.SealStop(f"{cell}: the decision record binds another analysis decisions payload")
    ft = AN.FrozenTransition.from_file(fz / "transition.npz")
    book = json.loads((fz / "rulebook.json").read_bytes())
    if AN.rulebook_sha256(book) != entry["rulebook_sha256"]:
        raise SE.SealStop(f"{cell}: the rulebook differs from the frozen one")
    with np.load(fz / "rule_anchors.npz") as z:
        S_anchor, d_anchor = z["S"], z["d"]
    A_tr, _, _ = VP.full_fit_arrays(cfg, cell, train["n"])
    pinv = TR.fit_pinv_all(A_tr.astype(np.float64), train["B"], np.isfinite(train["B"]), ft.keep, ft.fitted)
    pred = ft.predict(inf["A"])
    rnd = inf["randomisation"]
    rand = {"gradcam": {}, "grid": {} if rnd["grid"] is not None else None}
    for v in INF.RAND_VARIANTS:                           # full-length arrays, NaN outside the randomised rows
        rand["gradcam"][v] = np.full((test["n"], 16, 16), np.nan)
        rand["gradcam"][v][rnd["rows"]] = rnd["gradcam"][v]
        if rand["grid"] is not None:
            rand["grid"][v] = np.full((test["n"], 4, 4), np.nan)
            rand["grid"][v][rnd["rows"]] = rnd["grid"][v]
    return {"rec": rec, "ft": ft, "book": book, "pred": pred, "base": np.broadcast_to(ft.mean, pred.shape).copy(),
            "pinv": pinv(inf["A"]), "S": AN.symbols(book, pred[:, VP.RC]),
            "baselines": AN.fit_baselines(S_anchor, d_anchor, st), "rand": rand, "rand_seed": rnd["seed"],
            "d_model": AN.decide(inf["variants"]["full"][:, 0], rec), "inf": inf, "entry": entry}


def ne(reason: str, n_images: int = 0) -> dict:
    """A structured NE result (review M4)."""
    return {"value": None, "ne": True, "n_images": int(n_images), "reason": reason}


def criteria(book: dict, entry: dict, lb: float | None, qualified_coverage: dict) -> dict:
    """The D36-style criteria 1-3 (decision A10): qualified rules for both classes; the group bootstrap 95 % lower
    bound of balanced fidelity >= 0.70, an NE bound counting as NOT MET with the ne flag; qualified coverage."""
    idxs = [*range(len(book["rules"])), -1]
    cons = {i: (book["rules"][i]["consequent"] if i >= 0 else book["default"]["consequent"]) for i in idxs}
    c1 = {str(c): any(cons[i] == c for i in entry["qualified_rule_indices"]) for c in (0, 1)}
    return {"1_qualified_rules_for_both_classes": {"per_class": c1, "met": all(c1.values()),
                                                   "label": AN.QUALIFIED_LABEL},
            CRITERION_2: {"lower_bound": lb, "threshold": AN.CRITERION2_MIN_LOWER, "source": AN.CRITERION2_SOURCE,
                          "met": bool(lb is not None and lb >= AN.CRITERION2_MIN_LOWER), "ne": lb is None,
                          "ne_counts_as": "not met", "label": AN.QUALIFIED_LABEL},
            "3_qualified_coverage": {"reported": qualified_coverage, "threshold": None, "label": AN.QUALIFIED_LABEL},
            "not_computed": {"1_minority": "the plan asks for criteria 1-3 only (decision A10, departure 2)"}}


def rules_block(ctx: dict, routes: dict | None, baselines: dict, reason: str | None = None) -> dict:
    book, entry = ctx["book"], ctx["entry"]
    lb = None if routes is None else (routes["balanced_fidelity"].get("ci95") or [None])[0]
    qc = ne(reason) if routes is None else routes["qualified_coverage"]
    return {"routes": ne(reason) if routes is None else routes, "qualified_means": entry["qualified_means"],
            "label": AN.QUALIFIED_LABEL,
            "caveat": "validation was reused for calibration and decoders: agreement is descriptive, not "
                      "certification; criteria are reported with this caveat",
            "criteria": criteria(book, entry, lb, qc), "baselines": baselines}


def empty_subset(ctx: dict, reason: str) -> dict:
    """Every section 8-9 estimate of one cell on a subset WITHOUT rows: structured NE with n_images 0 (review M4)."""
    e = ne(reason)
    loc = {"model": "full-train model, identity view", "gradcam": e, "randomisation_gradcam": e}
    if ctx["inf"]["grid"] is not None:
        loc.update(grid=e, grid_minus_gradcam_4x4=e, randomisation_grid=e)
    base = {name: {"fidelity": e, "balanced_fidelity": e, "criterion_2_met": False, "criterion_2_ne": True}
            for name in BASELINES}
    return {"n_images": 0, "ne": True, "reason": reason, "rho_mae": e, "rho_rmse": e, "pinv_comparator": e,
            "presence_decoding": e, "classification": {v: e for v in INF.VARIANTS}, "localisation": loc,
            "rules": rules_block(ctx, None, base, reason)}


def randomisation_block(ctx: dict, test: dict, r: np.ndarray, kind: str, bs) -> dict:
    """A11: the change randomised - trained of the full-train model's maps on the subset's melanoma positives."""
    trained = ctx["inf"]["gradcam"] if kind == "gradcam" else ctx["inf"]["grid"]
    pos = r & (test["Y"][:, 0] == 1)
    info = {"model": "full-train model", "view": "identity", "variants": list(INF.RAND_VARIANTS),
            "seed": ctx["rand_seed"], "repeats": 1, "rows": "test melanoma positives of this subset",
            "n_melanoma_positives": int(pos.sum())}
    if not pos.any():
        return {**info, **ne("no melanoma-positive image in this subset")}
    rnd = {v: m[r] for v, m in ctx["rand"][kind].items()}
    return {**info, "change": AN.randomisation_change(trained[r], rnd, test["lesion64"][r], test["pattern64"][r],
                                                      test["present"][r], bs)}


def subset_estimates(ctx: dict, test: dict, r: np.ndarray, bs, st: dict) -> tuple[dict, dict | None]:
    """Every section 8-9 test estimate of one cell on the rows ``r`` (bootstrap ``bs`` over those rows). A subset
    without rows gives structured NE results (M4) and no pooled arrays."""
    if not r.any():
        return empty_subset(ctx, "the subset has no image (n_images 0)"), None
    ft, book, inf, entry = ctx["ft"], ctx["book"], ctx["inf"], ctx["entry"]
    pred, base, B, g = ctx["pred"][r], ctx["base"][r], test["B"][r], test["groups"][r]
    mae, _ = AN.rho_analysis(pred, base, B, g, ft.fitted, bs, st, "mae")
    rmse, _ = AN.rho_analysis(pred, base, B, g, ft.fitted, bs, st, "rmse")
    out = {"n_images": int(r.sum()), "rho_mae": mae, "rho_rmse": rmse,
           "pinv_comparator": AN.pinv_comparator(ctx["pinv"][r], base, B, bs, AN.estimable_targets(mae)),
           "presence_decoding": AN.presence_decoding(pred, B, bs)}
    out["classification"] = {}
    for v in INF.VARIANTS:                                  # one class -> NE (A9: never a stop at test)
        cal = entry["variants"][v]
        P = AN.calibrated(inf["variants"][v][r], cal["temperatures"])
        out["classification"][v] = AN.classification(P, test["Y"][r], np.full(int(r.sum()), cal["t_model"]), bs, st)
    les, pat, pres, cen = test["lesion64"][r], test["pattern64"][r], test["present"][r], test["centre_hits"][r]
    loc = {"model": "full-train model, identity view",
           "gradcam": AN.localisation(inf["gradcam"][r], les, pat, pres, bs, cen),
           "randomisation_gradcam": randomisation_block(ctx, test, r, "gradcam", bs)}
    if inf["grid"] is not None:
        loc["grid"] = AN.localisation(inf["grid"][r], les, pat, pres, bs, cen)
        loc["grid_minus_gradcam_4x4"] = AN.grid_minus_gradcam(inf["grid"][r], inf["gradcam"][r], les, pat, pres, bs)
        loc["randomisation_grid"] = randomisation_block(ctx, test, r, "grid", bs)
    out["localisation"] = loc
    Sm, d = ctx["S"][r], ctx["d_model"][r]
    dec, fired = AN.apply_rulebook(book, Sm)
    q = np.isin(fired, entry["qualified_rule_indices"])
    routes = AN.route_metrics(dec, d, fired, q, bs)
    baselines = {}
    for name, bp in AN.predict_baselines(ctx["baselines"], Sm).items():
        if bp is None:
            baselines[name] = ne("no attribute in the rulebook's symbols", int(r.sum()))
            continue
        bf = AN.stat_ci(bs, np.ones(len(d), bool), lambda i, bp=bp: AN.balanced_fidelity(bp[i], d[i]))
        blb = (bf.get("ci95") or [None])[0]
        baselines[name] = {
            "fidelity": AN.stat_ci(bs, np.ones(len(d), bool), lambda i, bp=bp: float(np.mean(bp[i] == d[i]))),
            "balanced_fidelity": bf, "criterion_2_met": bool(blb is not None and blb >= AN.CRITERION2_MIN_LOWER),
            "criterion_2_ne": blb is None}
    out["rules"] = rules_block(ctx, routes, baselines)
    pooled = {"pred": pred, "base": base, "ref": B, "groups": g, "fitted": ft.fitted, "res_mae": mae, "res_rmse": rmse}
    return out, pooled


def empty_factorial(reason: str) -> dict:
    """Q2 on a subset without rows: structured NE per planned contrast (M4)."""
    return {bb: {"contrast": f"{g} - {p}", "primary": bb == "convnext_tiny", "mae": ne(reason), "rmse": ne(reason)}
            for bb, (g, p) in {"convnext_tiny": ("cnxt_grid", "cnxt_gap"), "resnet50": ("rn50_grid", "rn50_gap")}.items()}


# ------------------------------------------------------------------------------------------------ seeds 2-3 (1642)
def seed_context(cfg: dict, seed_key: str, cell: str, entry: dict, test: dict, inf: dict, st: dict) -> dict:
    """``cell_context`` for a seed 2-3 full-train model: its OWN frozen payloads from
    ``frozen/sensitivity/<seed>/<cell>`` (each checked against the sensitivity freeze entry), applied to its test
    inference. No seed 1 frozen file is read."""
    fz = VP.sensitivity_dir(cfg) / seed_key / cell
    rec = AN.load_decision_record(fz / "decision_record.json", entry["decision_record_sha256"])
    if rec.get("analysis_decisions_sha256") != st["analysis_decisions_sha256"]:
        raise SE.SealStop(f"{seed_key} {cell}: the decision record binds another analysis decisions payload")
    ft = AN.FrozenTransition.from_file(fz / "transition.npz")
    book = json.loads((fz / "rulebook.json").read_bytes())
    if AN.rulebook_sha256(book) != entry["rulebook_sha256"]:
        raise SE.SealStop(f"{seed_key} {cell}: the rulebook differs from the sensitivity-frozen one")
    with np.load(fz / "rule_anchors.npz") as z:
        S_anchor, d_anchor = z["S"], z["d"]
    pred = ft.predict(inf["A"])
    rnd = inf["randomisation"]
    rand = {"gradcam": {}, "grid": {} if rnd["grid"] is not None else None}
    for v in INF.RAND_VARIANTS:
        rand["gradcam"][v] = np.full((test["n"], 16, 16), np.nan)
        rand["gradcam"][v][rnd["rows"]] = rnd["gradcam"][v]
        if rand["grid"] is not None:
            rand["grid"][v] = np.full((test["n"], 4, 4), np.nan)
            rand["grid"][v][rnd["rows"]] = rnd["grid"][v]
    return {"rec": rec, "ft": ft, "book": book, "S": AN.symbols(book, pred[:, VP.RC]),
            "baselines": AN.fit_baselines(S_anchor, d_anchor, st), "rand": rand, "rand_seed": rnd["seed"],
            "d_model": AN.decide(inf["variants"]["full"][:, 0], rec), "inf": inf, "entry": entry}


def seed_subset_estimates(ctx: dict, test: dict, r: np.ndarray, bs, st: dict) -> dict:
    """The PI FINAL 1642 endpoints of one seed 2-3 full-train model on the rows ``r``, with the functions of
    ``subset_estimates``: classification and calibration (variants ``full`` and ``full_tta``, the seed's own frozen
    validation temperatures and thresholds), test localisation (Grad-CAM, grid, grid minus Grad-CAM, the randomisation
    control) and the full-train rulebook (routes, criteria 1-3, baselines). A subset without rows is structured NE."""
    inf, entry, n_r = ctx["inf"], ctx["entry"], int(r.sum())
    if not n_r:
        reason = "the subset has no image (n_images 0)"
        e = ne(reason)
        loc = {"model": "full-train model, identity view", "gradcam": e, "randomisation_gradcam": e}
        if inf["grid"] is not None:
            loc.update(grid=e, grid_minus_gradcam_4x4=e, randomisation_grid=e)
        base = {name: {"fidelity": e, "balanced_fidelity": e, "criterion_2_met": False, "criterion_2_ne": True}
                for name in BASELINES}
        return {"status": "evaluated", "n_images": 0, "ne": True, "reason": reason,
                "classification": {v: e for v in INF.FULL_VARIANTS}, "localisation": loc,
                "rules": rules_block(ctx, None, base, reason)}
    out = {"status": "evaluated", "n_images": n_r, "classification": {}}
    for v in INF.FULL_VARIANTS:
        cal = entry["variants"][v]
        P = AN.calibrated(inf["variants"][v][r], cal["temperatures"])
        out["classification"][v] = AN.classification(P, test["Y"][r], np.full(n_r, cal["t_model"]), bs, st)
    les, pat, pres, cen = test["lesion64"][r], test["pattern64"][r], test["present"][r], test["centre_hits"][r]
    loc = {"model": "full-train model, identity view",
           "gradcam": AN.localisation(inf["gradcam"][r], les, pat, pres, bs, cen),
           "randomisation_gradcam": randomisation_block(ctx, test, r, "gradcam", bs)}
    if inf["grid"] is not None:
        loc["grid"] = AN.localisation(inf["grid"][r], les, pat, pres, bs, cen)
        loc["grid_minus_gradcam_4x4"] = AN.grid_minus_gradcam(inf["grid"][r], inf["gradcam"][r], les, pat, pres, bs)
        loc["randomisation_grid"] = randomisation_block(ctx, test, r, "grid", bs)
    out["localisation"] = loc
    Sm, d = ctx["S"][r], ctx["d_model"][r]
    dec, fired = AN.apply_rulebook(ctx["book"], Sm)
    routes = AN.route_metrics(dec, d, fired, np.isin(fired, entry["qualified_rule_indices"]), bs)
    baselines = {}
    for name, bp in AN.predict_baselines(ctx["baselines"], Sm).items():
        if bp is None:
            baselines[name] = ne("no attribute in the rulebook's symbols", n_r)
            continue
        bf = AN.stat_ci(bs, np.ones(len(d), bool), lambda i, bp=bp: AN.balanced_fidelity(bp[i], d[i]))
        blb = (bf.get("ci95") or [None])[0]
        baselines[name] = {
            "fidelity": AN.stat_ci(bs, np.ones(len(d), bool), lambda i, bp=bp: float(np.mean(bp[i] == d[i]))),
            "balanced_fidelity": bf, "criterion_2_met": bool(blb is not None and blb >= AN.CRITERION2_MIN_LOWER),
            "criterion_2_ne": blb is None}
    out["rules"] = rules_block(ctx, routes, baselines)
    return out


def sensitivity_test(cfg: dict, sfz: dict, test: dict, masks: dict, boots: dict, positives: np.ndarray, st: dict,
                     dev: torch.device, out: Path, log) -> dict:
    """PI FINAL 20261119-1642 (B), inside the single test opening and AFTER every seed 1 output is written: each
    seed 2-3 full-train model the sensitivity freeze evaluated (``sfz`` from ``validation_pass.
    verify_sensitivity_freeze``) is inferred on test (its checkpoint must re-hash to the frozen one) and estimated by
    ``seed_subset_estimates`` on the same subsets and bootstraps as seed 1; a fit the freeze reports as not run (or
    evaluation_failed) keeps that status. A NON-INTEGRITY failure here (``validation_pass.seed_failure``; ruling L1)
    is recorded as ``evaluation_failed`` (class name only) and the opening goes on to COMPLETED; a checkpoint, record
    or rulebook mismatch (SealStop, DecisionRecordError) and every other error stop it as before. Writes ``TEST_SENSITIVITY_SEEDS.json`` (class SENSITIVITY) and returns the keys the COMPLETED record
    binds."""
    body = sfz["body"]
    results = {s: {"seeds": {}, "n_images": int(masks[s].sum())} for s in SUBSETS}
    for seed_key, cells in body["per_seed"].items():
        for s in SUBSETS:
            results[s]["seeds"][seed_key] = {"cells": {}}
        for cell, entry in cells.items():
            if entry.get("status") != "evaluated":
                rec = {"status": entry.get("status"), "evaluated": False}
                if "error_class" in entry:
                    rec["error_class"] = entry["error_class"]
                for s in SUBSETS:
                    results[s]["seeds"][seed_key]["cells"][cell] = dict(rec)
                continue
            try:
                inf = INF.full_model_inference(cfg, cell, Path(entry["ckpt_file"]), test["npy"], test["n"], dev,
                                               maps=True, rand_rows=positives)
                if inf["ckpt_sha256"] != entry["ckpt_sha256"]:
                    raise SE.SealStop(f"{seed_key} {cell}: the checkpoint differs from the sensitivity-frozen one")
                ctx = seed_context(cfg, seed_key, cell, entry, test, inf, st)
                got = {s: seed_subset_estimates(ctx, test, masks[s], boots[s], st) for s in SUBSETS}
            except Exception as exc:                                      # L1: non-integrity only; else it stops
                name = VP.seed_failure(exc)
                if name is None:
                    raise
                INF.release_memory()
                got = {s: VP.failed_entry(name) for s in SUBSETS}
                log.info("%s %s: test evaluation failed (%s); recorded, the opening goes on", seed_key, cell, name)
            for s in SUBSETS:
                results[s]["seeds"][seed_key]["cells"][cell] = got[s]
            log.info("%s %s: test estimates done (sensitivity)", seed_key, cell)
    atomic_write_json(out / SENSITIVITY_RESULTS, {
        "scope": "official test split, the same single opening (design plan 10 stage 9)",
        "class": VP.SENSITIVITY_CLASS, "primary_seed": 1, "role": VP.SENSITIVITY_ROLE,
        "endpoints": "full-train model: classification and calibration (full, full_tta), test localisation, the "
                     "full-train rulebook (routes, criteria 1-3, baselines)",
        "primary": "full_split", "sensitivity_subset": "clean_subset (no detected duplicate link to train)",
        "sensitivity_freeze_sha256": sfz["sha256"], "freeze_receipt_sha256": body["freeze_receipt_sha256"],
        "analysis_decisions_sha256": st["analysis_decisions_sha256"], "results": results, "label": AN.LABEL})
    return {"sensitivity_freeze_sha256": sfz["sha256"],
            "sensitivity_results_sha256": file_sha256(out / SENSITIVITY_RESULTS)}


def run(cfg: dict, run_cfg: dict, cells: tuple[str, ...], dev: torch.device, fit_dev: torch.device, log) -> dict:
    p = {k: Path(v) for k, v in cfg["paths"].items()}
    # ---------------------------------------------------------------- admission: metadata only, no test file
    SE.refuse_if_started(cfg, SE.TEST_OPENING)
    st = AN.settings(cfg)                                    # loads and checks the analysis decisions payload (M3)
    fz = SE.verify_freeze(cfg, VP.FROZEN_CODE_FILES)
    body = fz["body"]
    fits = VP.verify_full_study(cfg, fit_dev)                # all 24, whatever --cells says (H1)
    cells = VP.require_study_cells(cfg, cells)
    if sorted(body.get("cells", [])) != sorted(cells) or len(body["cells"]) != len(cells) or \
            sorted(body.get("per_cell", {})) != sorted(cells):
        raise SE.SealStop("the freeze receipt does not cover exactly the four configured cells")
    if set(body.get("study_fits", {})) != VP.study_fit_keys() or fits["fits"] != body["study_fits"]:
        raise SE.SealStop("the study fits differ from the frozen 24 (the exact key set and every hash)")
    if body.get("analysis_decisions_sha256") != st["analysis_decisions_sha256"]:
        raise SE.SealStop("the analysis decisions payload differs from the frozen one")
    if AN.canonical_json(body.get("settings")) != AN.canonical_json(st):
        raise SE.SealStop("the analysis settings differ from the frozen ones")
    if int(cfg["_run"]["randomization_seed"]) != AN.DECISION_VALUES["A11"]["seed"]:
        raise SE.SealStop("the run config's randomization_seed differs from the analysis decisions payload (A11)")
    sfz = VP.verify_sensitivity_freeze(cfg, fz["freeze_receipt_sha256"])   # seeds 2-3 (1642), metadata only
    _, started_sha = SE.write_started(cfg, SE.TEST_OPENING, {
        "freeze_receipt_sha256": fz["freeze_receipt_sha256"], "config_sha256": cfg["_config_sha256"],
        "code_sha256": body["code_sha256"], "code_commit": body["code_commit"], "cells": list(cells),
        "analysis_decisions_sha256": st["analysis_decisions_sha256"]})
    # ---------------------------------------------------------------- the single test opening
    items = DL.plan(cfg, run_cfg)
    DL.verify(items, p["raw"], p["root"] / "receipts")
    extract_test(items, p["raw"], p["extracted"], run_cfg["layout"])
    opening = {"started_sha256": started_sha, "freeze_receipt_sha256": fz["freeze_receipt_sha256"]}
    SE.build_test_cache(cfg, C.split_inputs(p["extracted"], "test"), p["cache"], int(run_cfg["run"]["cache_workers"]),
                        opening, code_sha256(VP.FROZEN_CODE_FILES), log)
    test_ident = C.verify_cache(p["cache"], "test")
    train, val, test = (VP.load_split(p["cache"], s) for s in ("train", "validation", "test"))
    audit, clean = duplicate_audit(cfg, train, val, test)
    masks = {"full_split": np.ones(test["n"], dtype=bool), "clean_subset": clean}
    boots = {s: AN.bootstrap(test["groups"][m], st) if m.any() else None for s, m in masks.items()}
    results = {s: {"cells": {}} for s in SUBSETS}
    pooled = {s: {} for s in SUBSETS}
    positives = np.flatnonzero(test["Y"][:, 0] == 1)         # A11: the randomisation rows (melanoma positives)
    for cell in cells:
        inf = INF.cell_inference(cfg, cell, test["npy"], test["n"], dev, maps=True, rand_rows=positives)
        if inf["ckpt_sha256"] != body["per_cell"][cell]["ckpt_sha256"]:
            raise SE.SealStop(f"{cell}: a checkpoint differs from the frozen one")
        ctx = cell_context(cfg, cell, body["per_cell"][cell], train, test, inf, st)
        for s in SUBSETS:
            results[s]["cells"][cell], pc = subset_estimates(ctx, test, masks[s], boots[s], st)
            if pc is not None:
                pooled[s][cell] = pc
        log.info("%s: test estimates done", cell)
    for s in SUBSETS:
        n_s = int(masks[s].sum())
        results[s]["factorial"] = (AN.factorial(pooled[s], boots[s], st) if n_s
                                   else empty_factorial("the subset has no image (n_images 0)"))
        results[s]["n_images"] = n_s
        if not n_s:
            results[s].update(ne=True, reason="the subset has no image (n_images 0)")
    out = p["results"] / "test_opening"
    atomic_write_json(out / RESULTS, {
        "scope": "official test split, opened once after the freeze receipt (design plan 10 stage 9)",
        "primary": "full_split", "sensitivity": "clean_subset (no detected duplicate link to train)",
        "duplicate_audit": audit, "freeze_receipt_sha256": fz["freeze_receipt_sha256"],
        "analysis_decisions_sha256": st["analysis_decisions_sha256"],
        "test_cache_receipt_sha256": test_ident["receipt_sha256"], "results": results, "label": AN.LABEL})
    res_sha = file_sha256(out / RESULTS)
    # ---------------------------------------------------------------- seeds 2-3: after every seed 1 output (1642 B)
    sens = sensitivity_test(cfg, sfz, test, masks, boots, positives, st, dev, out, log)
    SE.write_completed(cfg, SE.TEST_OPENING, {"freeze_receipt_sha256": fz["freeze_receipt_sha256"],
                                              "results_sha256": res_sha,
                                              "test_cache_receipt_sha256": test_ident["receipt_sha256"], **sens})
    log.info("test opening complete")
    return {"results_sha256": res_sha}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-config", required=True)
    ap.add_argument("--cells", nargs="+", choices=T.CELL_IDS, default=list(T.CELL_IDS),
                    help="must be exactly the four configured cells (a subset or a duplicate is refused)")
    ap.add_argument("--fit-device", choices=("cuda", "cpu"), default="cuda",
                    help="the device the 24 study fits ran on (cpu: synthetic tests only)")
    ap.add_argument("--allow-cpu", action="store_true", help="synthetic CPU tests only")
    a = ap.parse_args(argv)
    cfg = FIT.load_all(a.config, a.run_config)
    run_cfg = yaml.safe_load(Path(a.run_config).read_text(encoding="utf-8"))
    torch.set_num_threads(int(cfg["_run"]["torch_threads"]))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type != "cuda" and not a.allow_cpu:
        raise RuntimeError("the test opening runs on the GPU (--allow-cpu: synthetic tests only)")
    T.set_determinism(int(cfg["classifier"]["seed"]))
    log = get_logger("isic_test_opening", Path(cfg["paths"]["artifacts"]) / "sealing" / "test_opening.log")
    run(cfg, run_cfg, tuple(a.cells), dev, torch.device(a.fit_device), log)
    return 0


if __name__ == "__main__":
    sys.exit(main())
