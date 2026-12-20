#!/usr/bin/env python3
"""ISIC validation pass (design plan section 10 stage 7, single opening; section 11 variants; section 9 full-train
rulebook) and the freeze receipt (stage 8).

Admission, before any validation file is opened (in this order; any failure stops BEFORE the STARTED record):

* no VALIDATION_PASS record exists; the analysis decisions payload loads and matches the code (``analysis.settings``,
  review M3); the validation cache's LABEL-FREE admission witness exists (``CACHE_ADMISSION_validation.json``,
  published by the cache step, which runs only after the full completion verifier confirmed all 24 study fits;
  review N-H1); the code commit is named;
* the A.8 figure-selection record is given and valid (``figures.check_record``, reviews M1 and R-M1b): its candidate
  order and walk are recomputed from the verified train Part 2 / Part 3 bytes (read in memory) and it agrees with
  the verified train cache index;
* it is the record admitted before the first fit (``fit_admission.verify_witness``: the admission witness exists and
  the given record's SHA-256 equals the admitted one; review R-M1a);
* the FULL 24-fit completion verifier (``fit.verify_study_complete`` over all four cells, whatever ``--cells`` says)
  returns exactly the 24 study fit keys (review H1);
* ``--cells`` is exactly the four configured cells, each once (H1: there is no partial study opening);
* every fit start record binds that admission and is later than it, a smoke start exists and each of the 24 study
  fits has one (``fit_admission.check_starts``, R-M1a); the witness is also earlier than the lenient derived bound
  of the first study-fit training start (a secondary consistency check);
* the all-four-cell train-analysis receipt verifies now (``analyze_train.verify_receipt``, M2);
* seeds 2 and 3 (PI FINAL 20261119-1526: sensitivity only) are REPORTED, never required (``verify_completion``):
  per seed and fit ``complete``, ``not_run`` or ``incomplete``. A seed with an incomplete fit (started, not complete)
  is accepted only under THE study's single not-run declaration (register row l.144; integrator 20261119-144500Z
  ruling 5 and addendum 20261119-144800Z; ``isic2017.declaration``: ``<root>/logs/declarations/
  NOT_RUN_DECLARATION.json``, written by the cap monitor or the integrator, with its UTC, author, basis and
  evidence), given as ``--sensitivity-declaration <file>``; when that file exists it must be given, and no other file
  is accepted. Every unfinished seed 2-3 fit is then labelled ``not_run_declared``, and the declaration's file name,
  sha256, UTC, author, basis and evidence are copied into the block. The block goes into STARTED and the freeze
  receipt as ``sensitivity_seeds``;
  no seed 2-3 file is bound by the seed 1 freeze receipt and nothing of seeds 2-3 enters a seed 1 decision record,
  rulebook, threshold or estimate (their full-train models are evaluated afterwards, step 7 below).
  Seed 1 incomplete refuses as before;
* the validation cache witness binds the current config, train cache receipt and validation audit, and its 24-fit
  admission equals the current verification exactly: the same 24 keys and every hash equal (H1). Only the witness
  is read: the label-bearing receipt ``CACHE_RECEIPT_validation.json`` is NOT opened before STARTED (N-H1).

Then ``VALIDATION_PASS_STARTED.json`` is written atomically and exclusively, BEFORE the first validation file access
(the receipt and the cache members). After it, the receipt is re-hashed and must equal the digest the witness binds,
and its admission, config and ordered ids must equal the witness's. In the same run, per cell:

1. inference of the full-train and the five fold models on the validation canvases (``infer.cell_inference``);
2. per variant (full, ensemble, full_tta, ensemble_tta) the per-head temperatures and the max-F1 threshold of head 0
   on validation; a head without both classes stops (decision A9);
3. the full-train decision record (variant ``full``: T0, t_model; binding the analysis decisions payload), written and
   hashed BEFORE step 4;
4. the full-train transition on all train rows (A.2); the Boolean decoder thresholds on validation (A.4);
5. cuts, stability and discovery on the train anchors (one per group; inner out-of-fold features) with consequent
   d_model; the rulebook frozen and hashed (A.5);
6. the DESCRIPTIVE validation agreement of every rule, on the full split and the clean subset (validation is reused,
   so no rule is ever called CERTIFIED here; label "descriptive; validation reused; not certification", A10).

Then the freeze receipt (config hash, code commit and hashes, the analysis decisions payload, the train-analysis
receipt and its outputs, every weight hash, per cell and variant the temperatures and thresholds, the transitions,
decoders, cut points, rulebooks, the validation labels' hash and the figure-selection record, copied into the frozen
folder, with its admission witness and every fit start record) and the aggregate results. Every seed 1 output is
written at this point, before any seed 2-3 code runs.

7. Seeds 2-3 (PI FINAL 20261119-1642 B; ``sensitivity_freeze``), in the same run: each seed 2-3 full-train model
   whose fit is ``complete`` in the STARTED block gets steps 1-6 for the variants ``full`` and ``full_tta`` only
   (``freeze_seed_cell``: its own validation temperatures and threshold, decision record, full-train transition,
   decoders, rulebook on the same train anchors and descriptive validation agreement) under
   ``frozen/sensitivity/seed<n>/<cell>``; a fit that is not run or declared not run is reported as such and the pass
   goes on, and so is a non-integrity failure of one seed/cell (``evaluation_failed``, class name only: non-finite
   output, CUDA or allocation out of memory; integrator 20261119-233710Z ruling L1). Integrity errors still stop. Aggregates go to ``SENSITIVITY_SEEDS_RESULTS.json`` (class SENSITIVITY, never primary) and a separate
   exclusive ``frozen/sensitivity/SENSITIVITY_FREEZE.json`` binds them (it names the seed 1 freeze receipt; the seed
   1 receipt never names it). No seed 1 record, threshold, temperature or estimate is read for or changed by this
   step (the byte-identity test runs the openings with and without it).

Then ``VALIDATION_PASS_COMPLETED.json`` binds the freeze receipt, the results and the sensitivity freeze. A
STARTED record without COMPLETED refuses every rerun (STOP; a written integrator decision is needed).

Exploratory, not pre-registered.

    python isic/steps/validation_pass.py --config isic/configs/isic2017.yaml \
        --run-config isic/configs/isic2017_run.yaml --code-commit <sha> --figure-record <file>
"""
from __future__ import annotations

import argparse
import datetime
import io
import json
import os
import sys
from pathlib import Path

ISIC = Path(__file__).resolve().parents[1]
REPO = ISIC.parent
for _p in (str(REPO / "src"), str(ISIC), str(ISIC / "steps"), str(ISIC / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import analyze_train as AT  # isic/steps/analyze_train.py: the stage 6 receipt and its verifier
import fit as FIT  # isic/steps/fit.py: the study fit identities and the completion verifier
import numpy as np
import pandas as pd
import torch
from isic2017 import analysis as AN
from isic2017 import cache as C
from isic2017 import declaration as DECL
from isic2017 import figures as FG
from isic2017 import fit_admission as FA
from isic2017 import infer as INF
from isic2017 import sealing as SE
from isic2017 import train as T
from isic2017.common import (
    atomic_write_bytes,
    atomic_write_json,
    code_sha256,
    file_sha256,
    get_logger,
)

# The code frozen by the receipt: the test opening runs only when these files are byte-identical to the frozen ones.
FROZEN_CODE_FILES = sorted({*FIT.CODE_FILES, *AT.CODE_FILES, "isic/isic2017/analysis.py", "isic/isic2017/infer.py",
                            "isic/isic2017/sealing.py", "isic/isic2017/transition.py", "isic/isic2017/semtra.py",
                            "isic/isic2017/evaluate.py", "isic/isic2017/figures.py", "isic/steps/analyze_train.py",
                            "isic/isic2017/declaration.py",
                            "isic/steps/validation_pass.py", "isic/steps/test_opening.py",
                            "isic/scripts/download_isic2017.py", *FA.CODE_FILES})
RESULTS = "VALIDATION_PASS_RESULTS.json"
FIGURE_RECORD = "FIGURE_SELECTION_RECORD.json"
SENSITIVITY_ROLE = ("seed 1 is the declared primary run; seeds 2 and 3 are a sensitivity analysis only (per-seed "
                    "estimates and their range; no pooling, no seed selection, no hypothesis test) and feed no seed 1 "
                    "decision record, rulebook, threshold or other part of the seed 1 freeze; their full-train models "
                    "are evaluated in the same single openings, with their own validation temperatures and thresholds, "
                    "in a separate sensitivity freeze (PI FINAL 20261119-1642 B); a seed or fit that is not complete "
                    "is reported as not run, not run (declared) or partial, never dropped (PI FINAL 20261119-1526 "
                    "decision 2)")
SENSITIVITY_CLASS = ("sensitivity, not primary (PI FINAL 20261119-1642 B): per-seed estimates of seeds 1-3 and their "
                     "range; seed 1 primary; no pooling, no seed selection, no hypothesis test")
SENSITIVITY_SCHEMA = "isic2017.sensitivity_freeze/1"
SENSITIVITY_FREEZE = "SENSITIVITY_FREEZE.json"
SENSITIVITY_RESULTS = "SENSITIVITY_SEEDS_RESULTS.json"
RC = [AN.TIDX[t] for t in AN.RULE_TARGETS]
PC = [AN.TIDX[t] for t in AN.PRESENCE]


def study_fit_keys() -> set[str]:
    """The exact 24 study fit keys (four cells x folds 0-4 and full)."""
    return {f"{c}/{f}" for c in T.CELL_IDS for f in FIT.FITS}


def require_study_cells(cfg: dict, cells) -> tuple[str, ...]:
    """H1: a one-shot opening covers exactly the four configured cells, each once; returns them in study order."""
    cells, configured = tuple(cells), tuple(cfg["classifier"]["cells"])
    if sorted(configured) != sorted(T.CELL_IDS):
        raise SE.SealStop(f"the configured cells {list(configured)} are not the four study cells")
    if len(set(cells)) != len(cells):
        raise SE.SealStop(f"duplicate cells {list(cells)}: the opening covers exactly the four configured cells, "
                          "each once")
    if sorted(cells) != sorted(configured):
        raise SE.SealStop(f"the opening covers exactly the four configured cells {list(configured)}, not "
                          f"{list(cells)}; partial analyses are never a study opening")
    return tuple(T.CELL_IDS)


def verify_full_study(cfg: dict, fit_dev: torch.device) -> dict:
    """H1: the full completion verifier over all four cells (never the caller's selection), with exactly 24 keys."""
    fits = FIT.verify_study_complete(cfg, fit_dev, tuple(T.CELL_IDS))
    if set(fits["fits"]) != study_fit_keys():
        raise SE.SealStop("the completion verifier did not return exactly the 24 study fits")
    return fits


def declared(status: dict) -> dict:
    """One seed's ``fit.seed_status`` under a not-run declaration: each ``incomplete`` fit becomes
    ``not_run_declared`` (its reason kept); counts and the seed status are recomputed (``not_run`` when no fit is
    complete or incomplete, since row l.144 reports declared fits "in the same way" as not run)."""
    fits = {k: ({"status": "not_run_declared", "reason": r.get("reason", "")} if r["status"] == "incomplete" else r)
            for k, r in status["fits"].items()}
    n = {s: sum(f["status"] == s for f in fits.values())
         for s in ("complete", "incomplete", "not_run", "not_run_declared")}
    seed_state = ("complete" if n["complete"] == len(fits) else
                  "not_run" if n["complete"] == 0 and n["incomplete"] == 0 else "partial")
    return {**status, "status": seed_state, "counts": n, "fits": fits}


def sensitivity_block(cfg: dict, fit_dev: torch.device, fig_starts: dict, declaration: dict | None) -> dict:
    """Seeds 2 and 3 (PI FINAL 20261119-1526), REPORTED through ``fit.seed_status`` with their start records
    (``fit_admission.check_starts``): a fit that started but is not complete refuses unless THE not-run declaration
    (``load_declaration``) exists, and is then labelled ``not_run_declared``; not-run and partial seeds are reported,
    never dropped."""
    if DECL.exists(cfg["paths"]["root"]) != (declaration is not None):
        raise SE.SealStop("the sensitivity block needs exactly the study's single not-run declaration when it exists, "
                          "and none otherwise (load_declaration)")
    covered = set(declaration["seeds"]) if declaration else set()
    seeds = {}
    for s in FIT.SENSITIVITY_SEEDS:
        started = frozenset(fig_starts["sensitivity_started"].get(f"seed{s}", []))
        status = FIT.seed_status(FIT.seeded(cfg, s), fit_dev, started)
        seeds[f"seed{s}"] = declared(status) if s in covered else status
    open_ = sorted(f"{k}:{fit}" for k, v in seeds.items() for fit, r in v["fits"].items() if r["status"] == "incomplete")
    if open_:
        raise SE.SealStop(f"sensitivity fits started but not complete ({', '.join(open_[:4])}): the opening comes "
                          "after all fits that run; only the study's single not-run declaration (row l.144; "
                          "--sensitivity-declaration <file>) reports them as not run")
    return {"primary_seed": FIT.PRIMARY_SEED, "role": SENSITIVITY_ROLE, "declaration": declaration,
            "seeds": seeds, "start_records": fig_starts["sensitivity_files"]}


def load_declaration(cfg: dict, given: str | Path | None) -> dict | None:
    """THE study's not-run declaration (addendum 20261119-144800Z): ``given`` must be the study's single file
    ``isic2017.declaration.path(<root>)``, which must be given whenever it exists; a malformed file refuses."""
    canonical = DECL.path(cfg["paths"]["root"])
    try:
        if given is None:
            if canonical.exists():
                raise SE.SealStop(f"the study's not-run declaration {canonical} exists: give it with "
                                  "--sensitivity-declaration (it is never left out)")
            return None
        d = DECL.load(given)
        if not canonical.exists() or DECL.load(canonical)["sha256"] != d["sha256"]:
            raise SE.SealStop(f"--sensitivity-declaration must be the study's single declaration {canonical}")
    except DECL.DeclarationError as exc:
        raise SE.SealStop(f"not-run declaration: {exc}") from None
    return d


def verify_completion(cfg: dict, fit_dev: torch.device, declaration: dict | None = None) -> dict:
    """The completion verifier of all seeds: seed 1 through the full 24-fit verifier (``verify_full_study``;
    incomplete refuses), seeds 2 and 3 through ``sensitivity_block`` (reported). Returns {"primary": ...,
    "sensitivity": ...}."""
    primary = verify_full_study(cfg, fit_dev)
    fig_starts = FA.check_starts(cfg, FA.verify_witness(cfg), study_fit_keys())
    return {"primary": primary, "sensitivity": sensitivity_block(cfg, fit_dev, fig_starts, declaration)}


def train_done_files(cfg: dict) -> list[Path]:
    return [FIT.fit_dirs(cfg, c, f, False)[0] / "train_done.json" for c in T.CELL_IDS for f in FIT.FITS]


def cache_witness(cfg: dict, cache: Path, fits: dict, train_inputs: dict) -> tuple[dict, str]:
    """N-H1, before STARTED: the LABEL-FREE admission witness of the validation cache (never its label-bearing
    receipt). It must bind the current config, the current train cache receipt and validation audit, the protected
    receipt by name and SHA-256, and a 24-fit admission equal to the current verification (H1). Returns (witness,
    its SHA-256)."""
    f = cache / C.witness_name("validation")
    raw = f.read_bytes()
    try:
        w = json.loads(raw)
    except ValueError:
        raise SE.SealStop(f"{f.name} is not valid JSON") from None
    adm = w.get("validation_admission") if isinstance(w, dict) else None
    prot = w.get("protected_receipt") if isinstance(w, dict) else None
    if not (isinstance(w, dict) and w.get("schema") == C.WITNESS_SCHEMA and w.get("split") == "validation"
            and w.get("label_free") is True and isinstance(prot, dict)
            and prot.get("name") == C.receipt_name("validation") and FG.SHA.fullmatch(str(prot.get("sha256")))):
        raise SE.SealStop(f"{f.name} is not a label-free validation cache admission witness")
    stale = [k for k, ok in (("config", w.get("config_sha256") == cfg["_config_sha256"]),
                             ("train cache", w.get("train_cache_receipt_sha256") == train_inputs["receipt_sha256"]),
                             ("validation audit", w.get("validation_audit_sha256")
                              == train_inputs["validation_audit"]["audit_sha256"])) if not ok]
    if stale:
        raise SE.SealStop(f"{f.name} binds another {', '.join(stale)}")
    if not isinstance(adm, dict) or adm.get("verified_by") != C.ADMISSION_BY or adm.get("fits") != fits["fits"]:
        raise SE.SealStop("the validation cache was not admitted by exactly the current, verified 24 study fits")
    return w, AN.sha256_bytes(raw)


def check_protected_receipt(cache: Path, witness: dict, vident: dict) -> None:
    """N-H1, AFTER STARTED: the re-hashed receipt equals the witness's digest, and its admission, config and ordered
    ids equal the witness's."""
    if vident["receipt_sha256"] != witness["protected_receipt"]["sha256"]:
        raise SE.SealStop("the validation cache receipt differs from the digest its admission witness binds")
    rec = json.loads((cache / C.receipt_name("validation")).read_bytes())
    if (rec.get("aggregates", {}).get("validation_admission") != witness["validation_admission"]
            or rec.get("config_sha256") != witness["config_sha256"]
            or rec.get("ordered_id_sha256") != witness["ordered_id_sha256"]):
        raise SE.SealStop("the validation cache receipt does not agree with its admission witness")


def load_split(cache: Path, split: str) -> dict:
    """A verified split's analysis arrays in index order (labels, targets and the A5 centre-point hits included: call
    only once the split's seal is past)."""
    idx = pd.read_parquet(cache / f"{split}_index.parquet")
    Bdf = pd.read_parquet(cache / f"{split}_B.parquet")
    if Bdf["image_id"].tolist() != idx["image_id"].tolist():
        raise AN.AnalysisStop(f"{split}_B is not in index order")
    B = Bdf[list(AN.TARGETS)].to_numpy(dtype=np.float64)
    return {"ids": idx["image_id"].to_numpy(), "groups": idx["group_id"].astype(str).to_numpy(),
            "Y": idx[list(INF.AD.HEADS)].to_numpy(dtype=np.float64), "B": B, "n": len(idx),
            "lesion64": np.load(cache / f"{split}_lesion_cov64.npy"),
            "pattern64": np.load(cache / f"{split}_pattern_cov64.npy"),
            "centre_hits": AN.check_centre_hits(np.load(cache / f"{split}_centre_hits.npy"), len(idx)),
            "present": B[:, PC], "npy": cache / f"{split}_canvas_512.npy", "dhash": cache / f"{split}_dhash_d4.npy"}


def full_fit_arrays(cfg: dict, cell: str, n: int) -> tuple[np.ndarray, np.ndarray, list[Path]]:
    out = Path(cfg["paths"]["artifacts"]) / cell / "full"
    if not np.array_equal(np.load(out / "rows.npy"), np.arange(n)):
        raise AN.AnalysisStop(f"{cell} full: the extracted rows are not every train image in index order")
    return np.load(out / "A.npy"), np.load(out / "logits.npy"), [out / "A.npy", out / "logits.npy"]


def freeze_cell(cfg: dict, cell: str, train: dict, val: dict, clean: np.ndarray, inf: dict, st: dict,
                labels_sha: str, log) -> tuple[dict, dict, dict[str, str]]:
    """Steps 2-6 of the module docstring for one cell. Returns (freeze entry, aggregate results, bound files)."""
    fz = SE.frozen_dir(cfg) / cell
    variants = {v: AN.calibrate_variant(inf["variants"][v], val["Y"], T.fit_temperature, T.max_f1_threshold)
                for v in INF.VARIANTS}
    rec = AN.decision_record({"cell": cell, "fit": "full", "variant": "full"}, variants["full"]["temperatures"],
                             variants["full"]["t_model"], {"fit_on": "official validation split",
                                                           "validation_labels_sha256": labels_sha,
                                                           "full_ckpt_sha256": inf["ckpt_sha256"]["full"]},
                             analysis_decisions_sha256=st["analysis_decisions_sha256"])
    rec_sha = AN.write_decision_record(fz / "decision_record.json", rec)        # BEFORE transition, decoders, rules
    A_tr, L_tr, full_files = full_fit_arrays(cfg, cell, train["n"])
    tf = AN.fit_transition(A_tr, train["B"], train["groups"], st)
    ft = AN.FrozenTransition.of(tf)
    atomic_write_bytes(fz / "transition.npz", ft.to_bytes())
    pred_val = ft.predict(inf["A"])
    dec = AN.fit_decoders(pred_val[:, PC], val["B"][:, PC], st)
    d_tr = AN.decide(L_tr[:, 0], rec)
    anchors = AN.anchor_rows(train["ids"], train["groups"], np.ones(train["n"], dtype=bool), st["anchor_salt"])
    feat = tf.ridge.oof                                                          # all train rows are fit rows
    book = AN.fit_rulebook(feat[anchors][:, RC], d_tr[anchors], train["groups"][anchors], dec, st, rec_sha)
    book_bytes = AN.canonical_json(book)
    atomic_write_bytes(fz / "rulebook.json", book_bytes)
    buf = io.BytesIO()
    np.savez(buf, S=AN.symbols(book, feat[anchors][:, RC]), d=d_tr[anchors])
    atomic_write_bytes(fz / "rule_anchors.npz", buf.getvalue())
    S_val = AN.symbols(book, pred_val[:, RC])
    d_val = AN.decide(inf["variants"]["full"][:, 0], rec)
    agree = {"full_split": AN.rule_agreement(book, S_val, d_val, label_tiers=False),
             "clean_subset": AN.rule_agreement(book, S_val[clean], d_val[clean], label_tiers=False)}
    idxs = [*range(len(book["rules"])), -1]
    qualified = [i for i, g in zip(idxs, agree["full_split"], strict=True) if g["meets_tier_thresholds_descriptively"]]
    files = {fz / n: None for n in ("decision_record.json", "transition.npz", "rulebook.json", "rule_anchors.npz")}
    bound = {str(f): file_sha256(f) for f in [*files, *full_files]}
    for fit, sha in inf["ckpt_sha256"].items():
        bound[str(INF.ckpt_file(cfg, cell, fit))] = sha
    entry = {"decision_record_sha256": rec_sha, "variants": variants,
             "transition_sha256": bound[str(fz / "transition.npz")], "transition_rank": int(ft.V.shape[1]),
             "decoders": {t: {k: d[k] for k in ("fitted", "theta", "delta") if k in d} for t, d in dec.items()},
             "cut_points": {a["name"]: a["cuts"] for a in book["attributes"] if a["kind"] == "continuous"},
             "rulebook_sha256": AN.sha256_bytes(book_bytes), "n_rules": len(book["rules"]),
             "rule_anchors_sha256": bound[str(fz / "rule_anchors.npz")], "qualified_rule_indices": qualified,
             "qualified_means": "matched >= 30 and Wilson lower bound >= 0.75 in the DESCRIPTIVE validation agreement",
             "qualified_label": AN.QUALIFIED_LABEL, "ckpt_sha256": inf["ckpt_sha256"]}
    result = {"variants": variants, "decision_record_sha256": rec_sha,
              "decoders": {t: {k: v for k, v in d.items()} for t, d in dec.items()}, "rulebook": book,
              "validation_agreement": agree, "agreement_label": AN.QUALIFIED_LABEL}
    log.info("%s: %d rules frozen; t_model %.4f", cell, len(book["rules"]), variants["full"]["t_model"])
    return entry, result, bound


# ------------------------------------------------------------------------------------------------ seeds 2-3 (1642)
def sensitivity_dir(cfg: dict) -> Path:
    """``<artifacts>/frozen/sensitivity``: the seed 2-3 sensitivity freeze, never the seed 1 ``frozen/<cell>``."""
    return SE.frozen_dir(cfg) / "sensitivity"


def seed_full_fit(cfg: dict, seed: int, cell: str) -> tuple[Path, Path]:
    """(artifacts folder, ``best.pt``) of the full-train fit of sensitivity seed ``seed`` (``fit.fit_dirs`` of the
    seeded config: ``<cell>/seed<n>/full``)."""
    if seed not in FIT.SENSITIVITY_SEEDS:
        raise SE.SealStop(f"seed {seed} is not a sensitivity seed")
    out, ck = FIT.fit_dirs(FIT.seeded(cfg, seed), cell, "full", False)
    return out, ck / "best.pt"


SEED_FAILURE_CAUGHT = ("isic2017.infer.NonFiniteOutput (non-finite logits, T0 or t_model of a seed 2-3 model)",
                       "torch.cuda.OutOfMemoryError",
                       "RuntimeError (exactly that class) whose message reports an out-of-memory allocation")
OOM_MESSAGES = ("out of memory", "can't allocate memory")


def seed_failure(exc: BaseException) -> str | None:
    """Integrator 20261119-233710Z ruling L1: the class name of a NON-INTEGRITY failure of one seed 2-3 evaluation,
    which the opening records as ``evaluation_failed`` and goes on (``SEED_FAILURE_CAUGHT``), or None: every other
    error stops the opening as before (SealStop, a hash, checksum or binding mismatch, a missing or changed frozen
    file, DecisionRecordError, AnalysisStop, an admission refusal, any other error). Only the class name is
    recorded, never the message."""
    if isinstance(exc, SE.SealStop):
        return None
    if isinstance(exc, (INF.NonFiniteOutput, torch.cuda.OutOfMemoryError)):
        return type(exc).__name__
    if type(exc) is RuntimeError and any(m in str(exc).lower() for m in OOM_MESSAGES):
        return type(exc).__name__
    return None


def failed_entry(name: str) -> dict:
    """The record of a seed/cell whose evaluation failed for a non-integrity reason (L1): class name only."""
    return {"status": "evaluation_failed", "evaluated": False, "error_class": name}


def seed_fit_arrays(out: Path, cell: str, n: int) -> tuple[np.ndarray, np.ndarray, list[Path]]:
    """``full_fit_arrays`` for a sensitivity seed's full-train folder ``out`` (same checks)."""
    if not np.array_equal(np.load(out / "rows.npy"), np.arange(n)):
        raise AN.AnalysisStop(f"{cell} {out.parent.name} full: the extracted rows are not every train image in order")
    return np.load(out / "A.npy"), np.load(out / "logits.npy"), [out / "A.npy", out / "logits.npy"]


def freeze_seed_cell(cfg: dict, seed: int, cell: str, train: dict, val: dict, clean: np.ndarray, inf: dict, st: dict,
                     labels_sha: str, log) -> tuple[dict, dict, dict[str, str]]:
    """Steps 2-6 of the module docstring for the FULL-TRAIN model of sensitivity seed ``seed`` (PI FINAL
    20261119-1642 B), with the same functions as ``freeze_cell`` and the variants ``full`` and ``full_tta`` (no fold
    model): its own validation temperatures and threshold, decision record, full-train transition, decoders, rulebook
    (the same train anchors) and descriptive validation agreement, all written under
    ``frozen/sensitivity/seed<n>/<cell>``. It reads no seed 1 frozen file and sets nothing of seed 1."""
    fz = sensitivity_dir(cfg) / f"seed{seed}" / cell
    out_dir, ckpt = seed_full_fit(cfg, seed, cell)
    variants = {v: AN.calibrate_variant(inf["variants"][v], val["Y"], T.fit_temperature, T.max_f1_threshold)
                for v in INF.FULL_VARIANTS}
    t0, tm = float(variants["full"]["temperatures"][INF.AD.HEADS[0]]), float(variants["full"]["t_model"])
    if not (np.isfinite(t0) and t0 > 0 and np.isfinite(tm)):              # L1: recorded, not a stop
        raise INF.NonFiniteOutput(f"seed {seed} {cell}: a non-finite T0 or t_model")
    rec = AN.decision_record({"cell": cell, "fit": "full", "variant": "full", "seed": seed, "class": "sensitivity"},
                             variants["full"]["temperatures"], variants["full"]["t_model"],
                             {"fit_on": "official validation split", "validation_labels_sha256": labels_sha,
                              "full_ckpt_sha256": inf["ckpt_sha256"]["full"]},
                             analysis_decisions_sha256=st["analysis_decisions_sha256"])
    rec_sha = AN.write_decision_record(fz / "decision_record.json", rec)        # BEFORE transition, decoders, rules
    A_tr, L_tr, full_files = seed_fit_arrays(out_dir, cell, train["n"])
    tf = AN.fit_transition(A_tr, train["B"], train["groups"], st)
    ft = AN.FrozenTransition.of(tf)
    atomic_write_bytes(fz / "transition.npz", ft.to_bytes())
    pred_val = ft.predict(inf["A"])
    dec = AN.fit_decoders(pred_val[:, PC], val["B"][:, PC], st)
    d_tr = AN.decide(L_tr[:, 0], rec)
    anchors = AN.anchor_rows(train["ids"], train["groups"], np.ones(train["n"], dtype=bool), st["anchor_salt"])
    feat = tf.ridge.oof
    book = AN.fit_rulebook(feat[anchors][:, RC], d_tr[anchors], train["groups"][anchors], dec, st, rec_sha)
    book_bytes = AN.canonical_json(book)
    atomic_write_bytes(fz / "rulebook.json", book_bytes)
    buf = io.BytesIO()
    np.savez(buf, S=AN.symbols(book, feat[anchors][:, RC]), d=d_tr[anchors])
    atomic_write_bytes(fz / "rule_anchors.npz", buf.getvalue())
    S_val = AN.symbols(book, pred_val[:, RC])
    d_val = AN.decide(inf["variants"]["full"][:, 0], rec)
    agree = {"full_split": AN.rule_agreement(book, S_val, d_val, label_tiers=False),
             "clean_subset": AN.rule_agreement(book, S_val[clean], d_val[clean], label_tiers=False)}
    idxs = [*range(len(book["rules"])), -1]
    qualified = [i for i, g in zip(idxs, agree["full_split"], strict=True) if g["meets_tier_thresholds_descriptively"]]
    files = [fz / n for n in ("decision_record.json", "transition.npz", "rulebook.json", "rule_anchors.npz")]
    bound = {str(f): file_sha256(f) for f in [*files, *full_files]}
    bound[str(ckpt)] = inf["ckpt_sha256"]["full"]
    entry = {"status": "evaluated", "seed": seed, "seed_value": FIT.seed_value(cfg, seed), "ckpt_file": str(ckpt),
             "decision_record_sha256": rec_sha, "variants": variants,
             "transition_sha256": bound[str(fz / "transition.npz")], "transition_rank": int(ft.V.shape[1]),
             "decoders": {t: {k: d[k] for k in ("fitted", "theta", "delta") if k in d} for t, d in dec.items()},
             "cut_points": {a["name"]: a["cuts"] for a in book["attributes"] if a["kind"] == "continuous"},
             "rulebook_sha256": AN.sha256_bytes(book_bytes), "n_rules": len(book["rules"]),
             "rule_anchors_sha256": bound[str(fz / "rule_anchors.npz")], "qualified_rule_indices": qualified,
             "qualified_means": "matched >= 30 and Wilson lower bound >= 0.75 in the DESCRIPTIVE validation agreement",
             "qualified_label": AN.QUALIFIED_LABEL, "ckpt_sha256": inf["ckpt_sha256"]}
    result = {"status": "evaluated", "variants": variants, "decision_record_sha256": rec_sha,
              "decoders": {t: {k: v for k, v in d.items()} for t, d in dec.items()}, "rulebook": book,
              "validation_agreement": agree, "agreement_label": AN.QUALIFIED_LABEL}
    log.info("seed %d %s: %d rules frozen (sensitivity)", seed, cell, len(book["rules"]))
    return entry, result, bound


def sensitivity_freeze(cfg: dict, sens: dict, cells: tuple[str, ...], train: dict, val: dict, clean: np.ndarray,
                       labels_sha: str, st: dict, dev: torch.device, freeze_sha: str, started_sha: str, log) -> dict:
    """PI FINAL 20261119-1642 (B), inside the single validation opening and AFTER the seed 1 freeze receipt is
    written: every seed 2-3 full-train model whose fit is ``complete`` in the STARTED block ``sens`` is frozen by
    ``freeze_seed_cell``; any other status (``not_run``, ``not_run_declared``) is reported as such and the pass goes
    on. A NON-INTEGRITY failure of one seed/cell (``seed_failure``; ruling L1) is recorded as ``evaluation_failed``
    with its class name only, and the pass goes on to COMPLETED; every other error stops it as before. Writes ``<results>/validation_pass/SENSITIVITY_SEEDS_RESULTS.json`` and the exclusive sensitivity freeze
    ``frozen/sensitivity/SENSITIVITY_FREEZE.json`` (its own body hash; it names the seed 1 freeze receipt, never the
    reverse). Returns the keys the COMPLETED record binds."""
    per_seed, results, bound = {}, {}, {}
    for s in FIT.SENSITIVITY_SEEDS:
        key, cells_e, cells_r = f"seed{s}", {}, {}
        for cell in cells:
            fstat = sens["seeds"][key]["fits"][f"{cell}/full"]
            if fstat["status"] != "complete":
                cells_e[cell] = cells_r[cell] = {"status": fstat["status"], "evaluated": False}
                continue
            _, ckpt = seed_full_fit(cfg, s, cell)
            try:
                inf = INF.full_model_inference(cfg, cell, ckpt, val["npy"], val["n"], dev, maps=False)
                e, r, b = freeze_seed_cell(cfg, s, cell, train, val, clean, inf, st, labels_sha, log)
            except Exception as exc:                                      # L1: non-integrity only; else it stops
                name = seed_failure(exc)
                if name is None:
                    raise
                INF.release_memory()
                cells_e[cell] = cells_r[cell] = failed_entry(name)
                log.info("seed %d %s: evaluation failed (%s); recorded, the pass goes on", s, cell, name)
                continue
            cells_e[cell], cells_r[cell] = e, r
            cells_e[cell]["full_complete_receipt_sha256"] = fstat["receipt_sha256"]
            bound.update(b)
        per_seed[key] = cells_e
        results[key] = {"seed": s, "seed_value": FIT.seed_value(cfg, s), "seed_status": sens["seeds"][key]["status"],
                        "cells": cells_r}
    out = Path(cfg["paths"]["results"]) / "validation_pass"
    atomic_write_json(out / SENSITIVITY_RESULTS, {
        "scope": "official validation split, the same single opening (design plan 10 stage 7)",
        "class": SENSITIVITY_CLASS, "primary_seed": FIT.PRIMARY_SEED, "role": SENSITIVITY_ROLE,
        "endpoints": "full-train model: variants full and full_tta (temperatures, thresholds), full-train rulebook "
                     "and its descriptive validation agreement",
        "seeds": results, "n_images": val["n"], "n_clean_subset": int(clean.sum()),
        "analysis_decisions_sha256": st["analysis_decisions_sha256"], "label": AN.LABEL})
    res_sha = file_sha256(out / SENSITIVITY_RESULTS)
    body = {"schema": SENSITIVITY_SCHEMA, "created_utc": SE.now_utc(), "run_id": cfg["run_id"],
            "config_sha256": cfg["_config_sha256"], "freeze_receipt_sha256": freeze_sha,
            "validation_pass_started_sha256": started_sha, "class": SENSITIVITY_CLASS, "role": SENSITIVITY_ROLE,
            "primary_seed": FIT.PRIMARY_SEED, "sensitivity_seeds": sens, "per_seed": per_seed,
            "sensitivity_results_sha256": res_sha, "bound_files": bound, "label": SE.LABEL}
    body["body_sha256"] = SE.body_sha256(body)
    path = sensitivity_dir(cfg) / SENSITIVITY_FREEZE
    sha = SE.exclusive_write_json(path, body)
    log.info("sensitivity freeze %s (seeds 2-3)", sha)
    return {"sensitivity_freeze_sha256": sha, "sensitivity_freeze": str(path), "sensitivity_results_sha256": res_sha}


def verify_sensitivity_freeze(cfg: dict, freeze_sha: str) -> dict:
    """The test-opening admission of the seed 2-3 sensitivity freeze, metadata only: the validation pass COMPLETED
    record binds its SHA-256; its schema and own body hash verify; it names the verified seed 1 freeze receipt; every
    bound file (frozen payloads, full-train arrays, checkpoints) re-hashes equal. Raises SealStop."""
    _, completed = SE.records(cfg, SE.VALIDATION_PASS)
    comp = json.loads(completed.read_bytes())
    path = sensitivity_dir(cfg) / SENSITIVITY_FREEZE
    if not comp.get("sensitivity_freeze_sha256") or not path.is_file():
        raise SE.SealStop("the validation pass completed without the seed 2-3 sensitivity freeze (PI FINAL 1642)")
    raw = path.read_bytes()
    sha = AN.sha256_bytes(raw)
    if sha != comp["sensitivity_freeze_sha256"]:
        raise SE.SealStop("the sensitivity freeze differs from the one the validation pass completed with")
    try:
        body = json.loads(raw)
    except ValueError:
        raise SE.SealStop("the sensitivity freeze is not valid JSON") from None
    if body.get("schema") != SENSITIVITY_SCHEMA or body.get("body_sha256") != SE.body_sha256(body):
        raise SE.SealStop("the sensitivity freeze fails its own hash")
    if body.get("freeze_receipt_sha256") != freeze_sha or body.get("config_sha256") != cfg["_config_sha256"]:
        raise SE.SealStop("the sensitivity freeze names another freeze receipt or config")
    for f, digest in body.get("bound_files", {}).items():
        if not Path(f).is_file() or file_sha256(f) != digest:
            raise SE.SealStop(f"a sensitivity-frozen file differs from the sensitivity freeze: {Path(f).name}")
    return {"sha256": sha, "body": body}


def run(cfg: dict, cells: tuple[str, ...], dev: torch.device, fit_dev: torch.device, code_commit: str | None,
        figure_record: str | None, log, declaration: dict | None = None) -> dict:
    # ---------------------------------------------------------------- admission: no validation file is opened here
    SE.refuse_if_started(cfg, SE.VALIDATION_PASS)
    st = AN.settings(cfg)                                    # loads and checks the analysis decisions payload (M3)
    cache = Path(cfg["paths"]["cache"])
    if not (cache / C.witness_name("validation")).is_file():  # existence only; the receipt is never touched here
        raise SE.SealStop("the validation cache admission witness is missing: the validation cache is built only "
                          "after the 24 verified fits")
    if not code_commit:
        raise SE.SealStop("the freeze receipt needs the code commit (--code-commit or ISIC_COMMIT)")
    _, _, _, train_inputs = FIT.load_inputs(cfg)
    try:                                                     # M1 / R-M1b: content, recomputed from train Part 2/3
        fig_raw, _, fig_summary, _ = FA.check_record(cfg, figure_record)
    except FG.FigureRecordError as exc:
        raise SE.SealStop(f"M1: {exc}") from None
    fig_sha = AN.sha256_bytes(fig_raw)
    try:                                                     # R-M1a: the record admitted before the first fit
        fig_adm = FA.verify_witness(cfg)
    except FA.AdmissionStop as exc:
        raise SE.SealStop(f"M1: {exc}") from None
    if fig_adm["figure_record_sha256"] != fig_sha:
        raise SE.SealStop("M1: the given figure-selection record is not the one admitted before the first fit")
    fits = verify_full_study(cfg, fit_dev)                   # all 24, whatever --cells says (H1)
    cells = require_study_cells(cfg, cells)
    try:
        fig_starts = FA.check_starts(cfg, fig_adm, study_fit_keys())
        derived = FG.earliest_fit_start(train_done_files(cfg))
        # finished_utc is truncated to the second, so the bound is the derived time plus that second
        if not FA.parse_us(fig_adm["utc"]) < FG._earliest(train_done_files(cfg))[0] + datetime.timedelta(seconds=1):
            raise FA.AdmissionStop(f"the admission ({fig_adm['utc']}) is not earlier than the derived first study-fit "
                                   f"training start ({derived['utc']})")
        atr = AT.verify_receipt(cfg, st, train_inputs, fits["fits"])
    except (FA.AdmissionStop, FG.FigureRecordError) as exc:
        raise SE.SealStop(f"M1: {exc}") from None
    except AT.ReceiptStop as exc:
        raise SE.SealStop(f"M2: {exc}") from None
    sens = sensitivity_block(cfg, fit_dev, fig_starts, declaration)   # reported, never bound
    vwit, vwit_sha = cache_witness(cfg, cache, fits, train_inputs)   # label-free only (N-H1)
    vrec_sha = vwit["protected_receipt"]["sha256"]
    code = code_sha256(FROZEN_CODE_FILES)
    _, started_sha = SE.write_started(cfg, SE.VALIDATION_PASS, {
        "config_sha256": cfg["_config_sha256"], "code_commit": code_commit, "code_sha256": code, "cells": list(cells),
        "study_fits": fits["fits"], "validation_cache_witness_sha256": vwit_sha,
        "validation_cache_receipt_sha256": vrec_sha,
        "analysis_decisions_sha256": st["analysis_decisions_sha256"], "analyze_train_receipt_sha256": atr["sha256"],
        "figure_selection_record_sha256": fig_sha, "figure_admission_sha256": fig_adm["witness_sha256"],
        "sensitivity_seeds": sens})
    # ---------------------------------------------------------------- the single validation opening
    vident = C.verify_cache(cache, "validation")            # the first validation read (the receipt), after STARTED
    check_protected_receipt(cache, vwit, vident)
    train, val = load_split(cache, "train"), load_split(cache, "validation")
    if set(train["ids"]) & set(val["ids"]):
        raise SE.SealStop("an image id is present in two official splits: the study stops (design plan 4)")
    linked = set(pd.read_parquet(cache / C.AUDIT_PAIRS)["validation_image_id"])
    clean = ~np.isin(val["ids"], sorted(linked))
    labels_sha = SE.labels_sha256(val["ids"], val["Y"], val["B"])
    entries, results, bound = {}, {}, {}
    for cell in cells:
        inf = INF.cell_inference(cfg, cell, val["npy"], val["n"], dev, maps=False)
        entries[cell], results[cell], b = freeze_cell(cfg, cell, train, val, clean, inf, st, labels_sha, log)
        bound.update(b)
    fig_copy = SE.frozen_dir(cfg) / FIGURE_RECORD
    atomic_write_bytes(fig_copy, fig_raw)
    bound[str(fig_copy)] = fig_sha
    bound[fig_adm["witness"]] = fig_adm["witness_sha256"]
    bound[fig_adm["figure_record"]] = fig_sha
    bound.update(fig_starts["bound_files"])
    bound[str(cache / C.witness_name("validation"))] = vwit_sha
    bound[str(AN.DECISIONS_FILE)] = st["analysis_decisions_sha256"]
    bound.update(atr["bound_files"])
    out = Path(cfg["paths"]["results"]) / "validation_pass"
    atomic_write_json(out / RESULTS, {
        "scope": "official validation split, opened once (design plan 10 stage 7)", "cells": results,
        "n_images": val["n"], "n_clean_subset": int(clean.sum()), "n_linked_to_train": int((~clean).sum()),
        "prevalence": {h: float(np.mean(val["Y"][:, k])) for k, h in enumerate(INF.AD.HEADS)},
        "analysis_decisions_sha256": st["analysis_decisions_sha256"], "label": AN.LABEL})
    res_sha = file_sha256(out / RESULTS)
    w = cfg["classifier"]["weights"]
    freeze_path, freeze_sha = SE.write_freeze_receipt(cfg, {
        "created_utc": SE.now_utc(), "run_id": cfg["run_id"], "config_sha256": cfg["_config_sha256"],
        "code_commit": code_commit, "code_sha256": code, "cells": list(cells), "train_inputs": train_inputs,
        "study_fits": fits["fits"], "validation_cache_receipt_sha256": vrec_sha,
        "validation_cache_witness_sha256": vwit_sha,
        "validation_labels_sha256": labels_sha, "imagenet_weights_sha256": {k: v["sha256"] for k, v in w.items()},
        "analysis_decisions_sha256": st["analysis_decisions_sha256"], "analysis_decisions_file": str(AN.DECISIONS_FILE),
        "analyze_train_receipt_sha256": atr["sha256"], "analyze_train_receipt": atr["path"],
        "figure_selection_record_sha256": fig_sha, "figure_selection_record": str(fig_copy),
        "figure_selection": {"schema": FG.SCHEMA, "strata": fig_summary,
                             "admission": {"witness_sha256": fig_adm["witness_sha256"], "witness": fig_adm["witness"],
                                           "utc": fig_adm["utc"], "admitted_record": fig_adm["figure_record"]},
                             "fit_starts": {k: v for k, v in fig_starts.items()
                                            if k not in ("bound_files", "sensitivity_files", "sensitivity_started")},
                             "derived_first_study_fit_training_start": derived},
        "validation_pass_started_sha256": started_sha, "validation_results_sha256": res_sha, "settings": st,
        "per_cell": entries, "bound_files": bound, "sensitivity_seeds": sens})
    # ---------------------------------------------------------------- seeds 2-3: after every seed 1 output (1642 B)
    sfz = sensitivity_freeze(cfg, sens, cells, train, val, clean, labels_sha, st, dev, freeze_sha, started_sha, log)
    SE.write_completed(cfg, SE.VALIDATION_PASS, {"freeze_receipt_sha256": freeze_sha,
                                                 "freeze_receipt": str(freeze_path), "results_sha256": res_sha,
                                                 **sfz})
    log.info("validation pass complete; freeze receipt %s", freeze_sha)
    return {"freeze_receipt_sha256": freeze_sha, "results_sha256": res_sha}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-config", required=True)
    ap.add_argument("--cells", nargs="+", choices=T.CELL_IDS, default=list(T.CELL_IDS),
                    help="must be exactly the four configured cells (a subset or a duplicate is refused)")
    ap.add_argument("--code-commit", default=os.environ.get("ISIC_COMMIT"))
    ap.add_argument("--figure-record", required=True,
                    help="the A.8 figure-selection record (mandatory; validated and hashed into the freeze receipt)")
    ap.add_argument("--fit-device", choices=("cuda", "cpu"), default="cuda",
                    help="the device the 24 study fits ran on (cpu: synthetic tests only)")
    ap.add_argument("--allow-cpu", action="store_true", help="synthetic CPU tests only")
    ap.add_argument("--sensitivity-declaration", default=None, metavar="FILE",
                    help="the study's single not-run declaration (isic2017.declaration); required when it exists")
    a = ap.parse_args(argv)
    cfg = FIT.load_all(a.config, a.run_config)
    torch.set_num_threads(int(cfg["_run"]["torch_threads"]))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type != "cuda" and not a.allow_cpu:
        raise RuntimeError("the validation pass runs on the GPU (--allow-cpu: synthetic tests only)")
    T.set_determinism(int(cfg["classifier"]["seed"]))
    log = get_logger("isic_validation_pass", Path(cfg["paths"]["artifacts"]) / "sealing" / "validation_pass.log")
    run(cfg, tuple(a.cells), dev, torch.device(a.fit_device), a.code_commit, a.figure_record, log,
        load_declaration(cfg, a.sensitivity_declaration))
    return 0


if __name__ == "__main__":
    sys.exit(main())
