#!/usr/bin/env python3
"""Step P2 of the ISIC case figure (PI FINAL 1655 item 15; rule ``isic2017.case_figure_rule/1``): ONE cluster job
that derives the out-of-fold TP/FN/FP/TN melanoma strata of cnxt_grid seed 1, selects per stratum the first
licence-eligible image in the rule's salted order through the outcome-blind licence table (step P1), and writes the
panel inputs of the (at most 4) selected images only. No per-image outcome of any other image leaves this job.

Admission, in this order (any failure refuses BEFORE any map array, fold array or image is read):

1. the output folder is a NEW folder under ``<root>/records/`` (not the records folder itself) and outside code/ and
   every study folder; it must be empty;
2. the rule record and the licence table equal their pins; ``ANALYZE_TRAIN_RECEIPT.json`` equals its pin and binds
   ``cnxt_grid.json`` (outputs); each fold's decision record and rulebook equal the hashes recorded there;
3. the train cache is loaded (``analyze_train.load_train``: the image ids AND the labels; the labels are not used
   until the admission completes), and the table validates against the rule and those train ids;
4. the fold fits verify (``fit.fold_records``: identity rebuilt, members re-hashed; an incomplete fold refuses);
   only then are the map arrays hashed and the fold arrays loaded, and the map arrays are re-hashed after loading.

Per outer fold k of cnxt_grid (the train analysis' own functions, unchanged): the fold's ``decision_record.json`` and
``rulebook.json`` must equal the SHA-256 recorded in ``cnxt_grid.json`` ``folds[k]``; d = decide(logits[:, 0]); the
transition is refit on the ``fit`` rows and its rank and lambdas must equal the recorded ones (else STOP: the refit
is not the analysed one); feat (inner out-of-fold on the fit rows), symbols, the fired rule and the gate tiers are
recomputed. Every train image must get exactly one out-of-fold decision (the fired rule per held-out row is used only
inside the job).

Writes, create-only, in the output folder: ``CASE_FIGURE_SELECTION.json`` (schema ``isic2017.case_figure_selection/1``)
and ``CASE_FIGURE_PANELS.npz`` (at most 4 rows, the selected ones only, else STOP: canvas, lesion and pattern
coverage, 16x16 Grad-CAM, 4x4 exact grid, decoded rule features and symbols). The maps are the STORED held-out arrays
of each image's own outer-fold fit (PI FINAL 1741); the selection binds the fold complete receipts, the fold
decision records and rulebooks, and the sha256 of every map array read. Both files go to the PC only into the lane's
records folder, never into a release (integrator 154000Z ruling (a)). Prints words only. Exploratory, post hoc.

    python isic/steps/case_figure_panels.py --config isic/configs/isic2017.yaml \
        --run-config isic/configs/isic2017_run.yaml --rule <CASE_FIGURE_RULE.json> --expect-rule-sha256 <hex> \
        --table <CASE_LICENCE_TABLE.json> --expect-table-sha256 <hex> --expect-receipt-sha256 <hex> \
        --out-dir <root>/records/case_figure

``--a8`` (Supplement Figure S4; PI FINALs 20261120-1931, 20261122-1120 section 4 and 20261122-1130): no selection is
made. The input is the FROZEN A.8 record ``<artifacts>/frozen/FIGURE_SELECTION_RECORD.json``, which must equal
``--expect-a8-sha256`` AND be the record the figure-admission witness binds; the train-analysis receipt binds the four
cells' files. Per cell (all four, seed 1): fold_records, the stored held-out maps hashed before and after loading,
and the same recomputation as above (each cell's out-of-fold melanoma decision). Every image of the record (at most
12 rows, per stratum main 1-2 then supplement 1-2) must be a train image whose label matches its stratum. Writes,
create-only, ``A8_FIGURE_SELECTION.json`` (``isic2017.a8_figure_selection/1``) and ``A8_FIGURE_PANELS.npz`` (canvas,
pattern coverage, 16x16 Grad-CAM per cell, 4x4 exact grid per grid cell). Words only: ``ADMITTED frozen_record ...``,
``A8_ROW <stratum> <slot><rank> ok``, ``A8_FIGURE_OK rows <n> of 12 selection_sha256 <hex>``.

    python isic/steps/case_figure_panels.py --config isic/configs/isic2017.yaml \
        --run-config isic/configs/isic2017_run.yaml --a8 --expect-a8-sha256 <hex> --expect-receipt-sha256 <hex> \
        --out-dir <root>/records/a8_figure
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ISIC = Path(__file__).resolve().parents[1]
REPO = ISIC.parent
for _p in (str(REPO / "src"), str(ISIC), str(ISIC / "steps")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import analyze_train as ATR  # the train analysis' own loaders (unchanged)
import fit as FIT
import numpy as np
import torch
from isic2017 import analysis as AN
from isic2017 import case_figure as CF
from isic2017 import fit_admission as FA
from isic2017 import sealing as SE
from isic2017.common import file_sha256, hash_ids, now_utc

SELECTION = "CASE_FIGURE_SELECTION.json"
PANELS = "CASE_FIGURE_PANELS.npz"
A8_SELECTION = "A8_FIGURE_SELECTION.json"     # Figure S4 (``--a8``; PI FINALs 1931 and 1130)
A8_PANELS = "A8_FIGURE_PANELS.npz"
A8_FROZEN_RECORD = "FIGURE_SELECTION_RECORD.json"     # <artifacts>/frozen/, the validation pass' copy of the record
STUDY_DIRS = ("raw", "extracted", "cache", "weights", "artifacts", "ckpt", "results")


class Refused(RuntimeError):
    """An admission or guard failure: nothing was read beyond the pins, nothing written."""


class Stop(RuntimeError):
    """A recomputation that does not reproduce the recorded train analysis: nothing is written."""


def inside(p: Path, base: Path) -> bool:
    try:
        p.resolve().relative_to(base.resolve())
        return True
    except ValueError:
        return False


def guard_out(cfg: dict, out_dir: Path, code_dir: Path) -> None:
    p = {k: Path(v) for k, v in cfg["paths"].items()}
    records = p["root"] / "records"
    if not out_dir.is_dir():
        raise Refused("the output folder does not exist")
    if not inside(out_dir, records) or out_dir.resolve() == records.resolve():
        raise Refused("the output folder is not a folder under <root>/records/")
    if any(inside(out_dir, f) for f in (code_dir, *(p[k] for k in STUDY_DIRS if k in p))):
        raise Refused("the output folder is inside the code folder or a study folder")
    if any(out_dir.iterdir()):
        raise Refused("the output folder is not empty (one selection per folder)")


def pinned(path: str, expect: str, what: str) -> bytes:
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expect:
        raise Refused(f"the {what} differs from its pin")
    return raw


def cell_folds(res_dir: Path, receipt: dict, cell: str) -> tuple[str, list[dict]]:
    """The cell's train-analysis file, bound by the receipt; per fold the recorded hashes, rank and lambdas."""
    cell_file = res_dir / f"{cell}.json"
    if receipt.get("outputs", {}).get(cell_file.name) != file_sha256(cell_file):
        raise Refused(f"{cell_file.name} is not the file the train-analysis receipt binds")
    folds = json.loads(cell_file.read_bytes())["folds"]
    keep = [{"decision_record_sha256": f["decision_record_sha256"], "rulebook_sha256": f["rulebook_sha256"],
             "rank": f["transition"]["rank"], "lambda": f["transition"]["lambda"]} for f in folds]
    return file_sha256(cell_file), keep


def admit_records(cfg: dict, a) -> dict:
    rule, rule_sha = CF.load_rule(a.rule, a.expect_rule_sha256)
    table = json.loads(pinned(a.table, a.expect_table_sha256, "licence table"))
    res_dir = Path(cfg["paths"]["results"]) / "train_analysis"
    receipt = json.loads(pinned(str(res_dir / ATR.RECEIPT), a.expect_receipt_sha256, "train-analysis receipt"))
    cell_sha, keep = cell_folds(res_dir, receipt, CF.CELL)
    return {"rule": rule, "rule_sha256": rule_sha, "table": table, "table_sha256": a.expect_table_sha256,
            "receipt_sha256": a.expect_receipt_sha256, "cell_file_sha256": cell_sha, "folds": keep}


def recompute(cfg: dict, data: dict, folds: list[dict], recorded: list[dict], st: dict,
              cell: str = CF.CELL) -> dict:
    """Per fold, the train analysis' own steps (analysis.crossfit_cell), checked against the recorded hashes."""
    n = len(data["image_ids"])
    rc = [AN.TIDX[t] for t in AN.RULE_TARGETS]
    d_pool, fired_pool, fold_of = np.full(n, -1), np.full(n, -2), np.full(n, -1)
    feat_pool = np.full((n, len(rc)), np.nan)
    books, tiers, sym_pool = {}, {}, {}
    rec_dir = Path(cfg["paths"]["artifacts"]) / "analysis" / cell
    groups, ids = np.asarray(data["groups"]).astype(str), data["image_ids"]
    for k, fd in enumerate(folds):
        role = data["roles"][:, k]
        fit, gate, held = (role == "fit"), (role == "gate"), (role == "heldout")
        dr, rb = rec_dir / f"fold{k}" / "decision_record.json", rec_dir / f"fold{k}" / "rulebook.json"
        if file_sha256(dr) != recorded[k]["decision_record_sha256"] or \
                file_sha256(rb) != recorded[k]["rulebook_sha256"]:
            raise Stop(f"fold {k}: the decision record or the rulebook differs from the recorded hash")
        rec, book = json.loads(dr.read_bytes()), json.loads(rb.read_bytes())
        d_f = AN.decide(fd["logits"][:, 0], rec)
        tf = AN.fit_transition(fd["A"][fit], data["B"][fit], groups[fit], st)
        lam = {t: AN._f(x) for t, x, f in zip(AN.TARGETS, tf.ridge.lam, tf.ridge.fitted, strict=True) if f}
        if int(tf.ridge.prep.rank) != recorded[k]["rank"] or lam != recorded[k]["lambda"]:
            raise Stop(f"fold {k}: the transition refit differs from the recorded rank or lambdas")
        allp = tf.ridge.predict(fd["A"])
        feat = allp.copy()
        feat[fit] = tf.ridge.oof
        S_all = AN.symbols(book, feat[:, rc])
        gate_rows = AN.rule_agreement(book, S_all[gate], d_f[gate], label_tiers=True)
        tiers[k] = {(i if i < len(book["rules"]) else -1): g["tier"] for i, g in enumerate(gate_rows)}
        _, fired = AN.apply_rulebook(book, S_all)
        d_pool[held], fired_pool[held], fold_of[held] = d_f[held], fired[held], k
        feat_pool[held] = feat[held][:, rc]
        for r in np.flatnonzero(held):
            sym_pool[int(r)] = S_all[r]
        books[k] = book
        if not np.array_equal(np.sort(fd["gradcam_rows"]), np.flatnonzero(held)):
            raise Stop(f"fold {k}: the attribution rows are not the held-out fold")
    if (fold_of < 0).any() or not np.isin(d_pool, (0, 1)).all():
        raise Stop("not every train image has exactly one out-of-fold decision")
    if hash_ids(list(ids)) != hash_ids(list(data["image_ids"])):
        raise Stop("the train ids changed")
    return {"d": d_pool, "fired": fired_pool, "fold": fold_of, "feat": feat_pool, "sym": sym_pool, "books": books,
            "tiers": tiers}


def rule_text(book: dict, i: int) -> dict:
    if i < 0:
        return {"rule": "default", "consequent": int(book["default"].get("consequent", 0)), "antecedents": []}
    r = book["rules"][i]
    return {"rule": r["rule_id"], "consequent": int(r["consequent"]),
            "antecedents": [{"attribute": book["attributes"][j]["name"], "symbol": int(v)}
                            for j, _, v in r["antecedents"]]}


def run(cfg: dict, a, dev: torch.device, log=print) -> dict:
    code_dir = ISIC.parent
    out_dir = Path(a.out_dir)
    guard_out(cfg, out_dir, code_dir)
    adm = admit_records(cfg, a)
    st = AN.settings(cfg)
    data, inputs = ATR.load_train(cfg)
    ids = [str(i) for i in data["image_ids"]]
    by_id = CF.validate_table(adm["table"], adm["rule"], adm["rule_sha256"], ids)
    n, ids_sha = len(ids), hash_ids(ids)
    mb, accum, choice = FIT.microbatch(cfg, CF.CELL, Path(cfg["paths"]["ckpt"]), dev)
    recs = FIT.fold_records(cfg, CF.CELL, mb, accum, choice, inputs, dev, None)     # identity + re-hash, folds 0-4
    n_outer = int(cfg["folds"]["n_outer"])
    map_inputs = {}
    for k in range(n_outer):                     # PI FINAL 1741: the stored held-out arrays, bound by sha256
        fdir, _ = FIT.fit_dirs(cfg, CF.CELL, str(k), False)
        map_inputs[f"fold{k}"] = {name: file_sha256(fdir / name) for name in
                                  ("gradcam_heldout.npy", "gradcam_rows.npy", "grid_contrib_heldout.npy")}
    folds = [ATR.load_fold(cfg, CF.CELL, k, n, ids_sha) for k in range(n_outer)]
    for k in range(n_outer):
        fdir, _ = FIT.fit_dirs(cfg, CF.CELL, str(k), False)
        if any(file_sha256(fdir / nm) != h for nm, h in map_inputs[f"fold{k}"].items()):
            raise Stop(f"fold {k}: a map array changed while it was read")
    log("ADMITTED rule table receipt cell_file folds")
    rc = recompute(cfg, data, folds, adm["folds"], st)
    truth = data["Y"][:, 0]
    strata = CF.stratify(ids, truth, rc["d"])
    salt = CF.salt_of(adm["rule"])
    sel = CF.select(strata, by_id, salt)
    CF.validate_selection(sel, strata, by_id, salt)
    row_of = {iid: r for r, iid in enumerate(ids)}
    canvas = np.load(Path(cfg["paths"]["cache"]) / "train_canvas_512.npy", mmap_mode="r")
    panels, cases = {}, {}
    for s in CF.STRATA:
        if sel[s]["selected"] is None:
            continue
        r = row_of[sel[s]["selected"]["isic_id"]]
        k = int(rc["fold"][r])
        fd = folds[k]
        pos = int(np.flatnonzero(fd["gradcam_rows"] == r)[0])
        i = int(rc["fired"][r])
        panels.update({f"{s}_canvas": np.asarray(canvas[r]), f"{s}_lesion64": data["lesion64"][r],
                       f"{s}_pattern64": data["pattern64"][r], f"{s}_gradcam16": fd["gradcam"][pos],
                       f"{s}_grid4": fd["grid"][pos], f"{s}_features": rc["feat"][r],
                       f"{s}_symbols": np.asarray(rc["sym"][r])})
        cases[s] = {"fold": k, "truth": int(truth[r]), "decision": int(rc["d"][r]),
                    "fired": {**rule_text(rc["books"][k], i), "gate_tier": rc["tiers"][k][i]},
                    "feature_names": list(AN.RULE_TARGETS),
                    "symbol_attributes": [x["name"] for x in rc["books"][k]["attributes"]]}
    if len(cases) > len(CF.STRATA) or len(panels) != len(cases) * 7:
        raise Stop("more than 4 rows, or a panel set that is not exactly the selected rows")   # ruling (a)
    rec = {"schema": CF.SELECTION_SCHEMA, "created_utc": now_utc(), "label": CF.LABEL,
           "fold_complete_receipts_sha256": [r["receipt_sha256"] for r in recs],
           "fold_records_sha256": {f"fold{k}": {"decision_record_sha256": adm["folds"][k]["decision_record_sha256"],
                                                "rulebook_sha256": adm["folds"][k]["rulebook_sha256"]}
                                   for k in range(n_outer)},
           "map_inputs_sha256": map_inputs,
           "rule_sha256": adm["rule_sha256"], "licence_table_sha256": adm["table_sha256"],
           "analyze_train_receipt_sha256": adm["receipt_sha256"], "cell_file_sha256": adm["cell_file_sha256"],
           "cell": CF.CELL, "seed": CF.SEED, "maps_source": "A", "strata": sel, "cases": cases,
           "panels_file": PANELS}
    pf = out_dir / PANELS
    with open(pf, "xb") as fh:
        np.savez(fh, **panels)
    rec["panels_sha256"] = file_sha256(pf)
    with open(out_dir / SELECTION, "xb") as fh:
        fh.write(CF.record_bytes(rec))
    for s in CF.STRATA:
        log(f"STRATUM {s} {sel[s]['disposition']}")
    log(f"CASE_FIGURE_OK selected {len(cases)} of 4 selection_sha256 {file_sha256(out_dir / SELECTION)}")
    return rec


# ------------------------------------------------- Figure S4 (``--a8``): the frozen A.8 selection, four cells, seed 1
def map_names(cell: str) -> tuple[str, ...]:
    """The stored held-out map arrays of a fold fit: Grad-CAM and its rows, plus the exact grid for a grid cell."""
    names = ("gradcam_heldout.npy", "gradcam_rows.npy")
    return (*names, "grid_contrib_heldout.npy") if FIT.is_grid(cell) else names


def admit_a8(cfg: dict, a) -> dict:
    """The frozen A.8 record equals its pin AND is the record the figure-admission witness binds; the train-analysis
    receipt equals its pin and binds each cell's file. Nothing else is read before this."""
    rec, sha = CF.load_a8_record(SE.frozen_dir(cfg) / A8_FROZEN_RECORD, a.expect_a8_sha256)
    try:
        w = FA.verify_witness(cfg)
    except FA.AdmissionStop:
        raise Refused("the figure-admission witness does not verify") from None
    if w["figure_record_sha256"] != sha:
        raise Refused("the frozen A.8 record is not the record the admission witness binds")
    res_dir = Path(cfg["paths"]["results"]) / "train_analysis"
    receipt = json.loads(pinned(str(res_dir / ATR.RECEIPT), a.expect_receipt_sha256, "train-analysis receipt"))
    cells = {}
    for cell in CF.A8_CELLS:
        cell_sha, keep = cell_folds(res_dir, receipt, cell)
        cells[cell] = {"cell_file_sha256": cell_sha, "folds": keep}
    return {"record": rec, "record_sha256": sha, "witness_sha256": w["witness_sha256"],
            "receipt_sha256": a.expect_receipt_sha256, "cells": cells}


def run_a8(cfg: dict, a, dev: torch.device, log=print) -> dict:
    """Figure S4 panels: every image of the frozen A.8 record (at most 12 rows), with the stored held-out Grad-CAM of
    all four cells and the exact grid of the two grid cells, each from the image's own outer-fold fit (PI FINAL 1741),
    and each cell's out-of-fold melanoma decision recomputed by the train analysis' own steps. No other image's
    decision leaves the job. Writes A8_FIGURE_SELECTION.json and A8_FIGURE_PANELS.npz, create-only."""
    out_dir = Path(a.out_dir)
    guard_out(cfg, out_dir, ISIC.parent)
    adm = admit_a8(cfg, a)
    rows = CF.a8_rows(adm["record"])
    st = AN.settings(cfg)
    data, inputs = ATR.load_train(cfg)
    ids = [str(i) for i in data["image_ids"]]
    n, ids_sha = len(ids), hash_ids(ids)
    row_of = {iid: r for r, iid in enumerate(ids)}
    if any(x["image"]["isic_id"] not in row_of for x in rows):
        raise Refused("an image of the A.8 record is not a train image")
    n_outer = int(cfg["folds"]["n_outer"])
    per_cell = {}
    for cell in CF.A8_CELLS:
        mb, accum, choice = FIT.microbatch(cfg, cell, Path(cfg["paths"]["ckpt"]), dev)
        recs = FIT.fold_records(cfg, cell, mb, accum, choice, inputs, dev, None)   # identity + re-hash, folds 0-4
        dirs = [FIT.fit_dirs(cfg, cell, str(k), False)[0] for k in range(n_outer)]
        map_inputs = {f"fold{k}": {nm: file_sha256(dirs[k] / nm) for nm in map_names(cell)} for k in range(n_outer)}
        folds = [ATR.load_fold(cfg, cell, k, n, ids_sha) for k in range(n_outer)]
        for k in range(n_outer):
            if any(file_sha256(dirs[k] / nm) != h for nm, h in map_inputs[f"fold{k}"].items()):
                raise Stop(f"{cell} fold {k}: a map array changed while it was read")
        per_cell[cell] = {"recs": recs, "map_inputs": map_inputs, "folds": folds}
    log("ADMITTED frozen_record witness receipt cell_files folds")
    for cell in CF.A8_CELLS:
        per_cell[cell]["rc"] = recompute(cfg, data, per_cell[cell]["folds"], adm["cells"][cell]["folds"], st, cell)
    fold_of = per_cell[CF.A8_CELLS[0]]["rc"]["fold"]
    if any(not np.array_equal(per_cell[c]["rc"]["fold"], fold_of) for c in CF.A8_CELLS):
        raise Stop("the cells do not share the outer-fold assignment")
    canvas = np.load(Path(cfg["paths"]["cache"]) / "train_canvas_512.npy", mmap_mode="r")
    panels, cases = {}, {}
    for x in rows:
        r, key = row_of[x["image"]["isic_id"]], x["key"]
        y = tuple(round(float(v)) for v in data["Y"][r, :2])
        if y != CF.A8_TRUTH[x["stratum"]]:
            raise Stop(f"row {key}: the train label differs from the record's stratum")
        k = int(fold_of[r])
        panels.update({f"{key}_canvas": np.asarray(canvas[r]), f"{key}_pattern64": data["pattern64"][r]})
        decisions = {}
        for cell in CF.A8_CELLS:
            fd = per_cell[cell]["folds"][k]
            pos = int(np.flatnonzero(fd["gradcam_rows"] == r)[0])
            panels[f"{key}_{cell}_gradcam16"] = fd["gradcam"][pos]
            if FIT.is_grid(cell):
                panels[f"{key}_{cell}_grid4"] = fd["grid"][pos]
            decisions[cell] = int(per_cell[cell]["rc"]["d"][r])
        cases[key] = {"stratum": x["stratum"], "slot": x["slot"], "rank": x["rank"], "fold": k,
                      "truth_melanoma": y[0], "decisions": decisions}
    per_row = 2 + len(CF.A8_CELLS) + sum(1 for c in CF.A8_CELLS if FIT.is_grid(c))
    if len(cases) > CF.A8_MAX_ROWS or len(cases) != len(rows) or len(panels) != len(cases) * per_row:
        raise Stop("more than 12 rows, or a panel set that is not exactly the record's rows")
    rec = {"schema": CF.A8_SELECTION_SCHEMA, "created_utc": now_utc(), "label": CF.A8_LABEL,
           "a8_record_sha256": adm["record_sha256"], "admission_witness_sha256": adm["witness_sha256"],
           "analyze_train_receipt_sha256": adm["receipt_sha256"], "seed": CF.SEED, "maps_source": "A",
           "cells": list(CF.A8_CELLS),
           "per_cell": {cell: {"cell_file_sha256": adm["cells"][cell]["cell_file_sha256"],
                               "fold_complete_receipts_sha256": [r["receipt_sha256"] for r in per_cell[cell]["recs"]],
                               "fold_records_sha256": {f"fold{k}": {
                                   "decision_record_sha256": adm["cells"][cell]["folds"][k]["decision_record_sha256"],
                                   "rulebook_sha256": adm["cells"][cell]["folds"][k]["rulebook_sha256"]}
                                   for k in range(n_outer)},
                               "map_inputs_sha256": per_cell[cell]["map_inputs"]} for cell in CF.A8_CELLS},
           "rows": [{"key": x["key"], "stratum": x["stratum"], "slot": x["slot"], "rank": x["rank"],
                     "image": x["image"]} for x in rows],
           "cases": cases, "panels_file": A8_PANELS}
    pf = out_dir / A8_PANELS
    with open(pf, "xb") as fh:
        np.savez(fh, **panels)
    rec["panels_sha256"] = file_sha256(pf)
    with open(out_dir / A8_SELECTION, "xb") as fh:
        fh.write(CF.record_bytes(rec))
    for x in rows:
        log(f"A8_ROW {x['stratum']} {x['slot']}{x['rank']} ok")
    log(f"A8_FIGURE_OK rows {len(cases)} of {CF.A8_MAX_ROWS} selection_sha256 {file_sha256(out_dir / A8_SELECTION)}")
    return rec


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="ISIC case figure and Figure S4, step P2 (one cluster job)")
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-config", required=True)
    ap.add_argument("--rule")
    ap.add_argument("--expect-rule-sha256")
    ap.add_argument("--table")
    ap.add_argument("--expect-table-sha256")
    ap.add_argument("--a8", action="store_true", help="Figure S4: the frozen A.8 record instead of a rule and table")
    ap.add_argument("--expect-a8-sha256")
    ap.add_argument("--expect-receipt-sha256", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--fit-device", choices=("cuda", "cpu"), default="cuda")
    a = ap.parse_args(argv)
    case_args = (a.rule, a.expect_rule_sha256, a.table, a.expect_table_sha256)
    try:
        if a.a8 and (any(v is not None for v in case_args) or not a.expect_a8_sha256):
            raise Refused("--a8 takes --expect-a8-sha256 and no rule or licence table")
        if not a.a8 and (any(v is None for v in case_args) or a.expect_a8_sha256 is not None):
            raise Refused("the case figure takes the rule, the licence table and their pins, and no A.8 pin")
        cfg = FIT.load_all(a.config, a.run_config)
        torch.set_num_threads(int(cfg["_run"]["torch_threads"]))
        (run_a8 if a.a8 else run)(cfg, a, torch.device(a.fit_device))
    except (Refused, CF.CaseFigureError) as exc:
        print(f"CASE_FIGURE_REFUSED {type(exc).__name__}")
        return 2
    except Stop as exc:
        print(f"CASE_FIGURE_STOP {exc}")
        return 1
    except Exception as exc:  # noqa: BLE001 (N6: any other failure prints its class only; no message, no path)
        print(f"CASE_FIGURE_STOP {type(exc).__name__}")
        return 1
    return 0


if __name__ == "__main__":
    os.environ.setdefault("PYTHONHASHSEED", "0")
    sys.exit(main())
