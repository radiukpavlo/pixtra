"""Stage I/O of the S17 audits that read the frozen seed-17 encoders: the decision-span audit (SPECIFICATION.md
§13.5.3) and the laterality flip-consistency diagnostic (§10.5). The maths is :mod:`cxr_audit.audits.decision_span`
and :mod:`cxr_audit.etm.core`; this module reads the run root and writes ``audits/<cell>/seed17/``.

Implementation readings (to confirm; listed in the coordination request):

* Decision span: the OLS is fitted on every train row and evaluated on every internal-test row, with the full-train
  encoder's latents and logits from S11 (both full-train tables read through
  :func:`cxr_audit.stageio.freeze.frozen_latent_table`: ``A``, logits companion and sidecar bound by FROZEN_RULES,
  unchanged, from exactly the fit of the authenticated full slot and in the frozen head order, all verified before
  any value is used; PI FINAL 1639, R1) and the full-train transition of S12; ``Z`` are that transition's reduced
  latent coordinates and the concept directions are the columns of ``W`` of the targets that pass the S13
  data-support gates and are fitted in that transition. ``N_null`` comes from ``configs/v4/audits.yaml``; the null
  seed is SPEC §13.5.3's 20260924 (the YAML still records 20260906 as ``[proposed]``). The 95 % interval of R^2 is
  the patient-cluster bootstrap of the test rows with the train fit held fixed. ``eta`` reads the head's linear
  weights from the checkpoint. Audited heads are the heads in rule scope of the cell; the core head's p-value belongs
  to family F8 (p-value status ``PROPOSED``), and auxiliary heads are secondary without a family.
* Flip diagnostic: every canvas of the test partition is passed through the full-train encoder as is and flipped
  horizontally (``extract.etm_passes.flip_canvas``): the primary S02 canvas for the ridge part (the canvas its
  transition was fitted on) and the §10.1 ETM canvas for the ETM part (the canvas its operator was fitted on). The
  ridge part compares the full-train transition's reconstructions over its fitted targets; a lateral target whose
  partner is not fitted is left out (and listed), since ``P_LR`` is undefined for it. The laterality category
  (``left``, ``right``, ``bilateral``, ``none``) uses the frozen Boolean states of ``core_left`` and ``core_right``
  from the core head's cut-points (``NE`` when either is not a usable Boolean attribute there); an image whose side
  state is ``uncertain`` or unavailable has no category (Codex review of c37f994, finding 7), a comparison is defined
  only where both the original and the flipped image have one, the total, eligible and undefined counts are
  reported, and the agreement is ``NE`` when no comparison is defined. The ETM part applies the operator of the
  selected gamma (S15) to the same images in the ETM's own coordinates ``(c_x, c_y, a)`` (the homogeneous constant
  left out), with ``c_x -> 1 - c_x`` as ``P_LR``.
* Failures (finding 8): a scientifically inestimable S15 selection (no gamma) is ``NE`` with its evidence (the frozen
  ``etm.json`` hash and the selection's reasons). Only an absent §10.1 cache is the pending condition
  (``PENDING_ETM_RENDERER``): a real audit refuses, a synthetic one records it and marks the report incomplete. Every
  integrity, schema, identity and alignment failure propagates. Per-image values go to a restricted parquet.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from cxr_audit.provenance.gating import FROZEN, FROZEN_RULES
from cxr_audit.stageio.common import (
    CORE_HEAD,
    DATASET,
    PRIMARY_SEED,
    load_transition,
    transition_targets,
    write_frame,
)
from cxr_audit.stageio.contract import ContractError
from cxr_audit.stageio.fitting import support_passed
from cxr_audit.stageio.freeze import frozen, frozen_latent_table
from cxr_audit.stageio.layout import read_json, write_json

ETM_COORDINATES = ("box_centroid_x", "box_centroid_y", "area_fraction")
BATCH = 16


def _encoder(ctx, cell: str):
    """The full-train encoder of ``cell`` whose head weights and forward passes the S17 audits use, pinned to
    ``FROZEN_ENCODERS.json`` before it is returned (Codex review of e766f86, finding 5), as S11 and S15 pin theirs: a
    self-consistently rehashed replacement fit is refused."""

    from cxr_audit.extract.latents import require_frozen_checkpoint
    from cxr_audit.stageio.fitting import frozen_head_order
    from cxr_audit.stageio.inputs import load_checkpoint

    fit = load_checkpoint(ctx.layout, cell, PRIMARY_SEED, "full", heads=frozen_head_order(ctx),
                          synthetic_allowed=ctx.synthetic)
    require_frozen_checkpoint(ctx.root, fit.fit_id, fit.sha256)
    return fit.model, fit.sha256, fit.heads


# --- decision span (§13.5.3) ----------------------------------------------------------------------------------------

def decision_span(ctx, cell: str, heads: Sequence[str], *, split: str, patients: Mapping[str, Any],
                  draws) -> dict[str, Any]:
    """E31-E32 and eta per audited head of one cell; ``patients`` maps each test ``sample_id`` to its patient.

    Outcome-aware (O17). Under outcome (i) every read is bound to FROZEN_RULES as at 482db2d. Under outcome (ii),
    after S17's admission of the record (``freeze.nonrule_consumer_admission``), the full transition and the S13
    report (either class, ``s13_receipt`` or ``s13_data_support_report``) are read through the record, and the fit and
    eval latent tables through ``freeze.nonrule_latent_table`` (``locked.products`` for a joint-path cell, the section
    4.7 route for a full-train-only cell)."""

    from cxr_audit.audits import decision_span as ds
    from cxr_audit.config import load_v4
    from cxr_audit.eval.bootstrap import percentile_interval
    from cxr_audit.stageio.freeze import (
        NONRULE_PREFREEZE,
        nonrule_latent_table,
        run_outcome,
    )
    from cxr_audit.transition.preprocess import apply_coordinates

    cfg = load_v4("audits")["decision_span"]
    if run_outcome(ctx.root) == "ii":
        T = load_transition(frozen(ctx, ctx.layout.transition(cell, PRIMARY_SEED, "full"), NONRULE_PREFREEZE))
        tables = {"fit": nonrule_latent_table(ctx, cell, PRIMARY_SEED, "train"),
                  "eval": nonrule_latent_table(ctx, cell, PRIMARY_SEED, split)}
        gate_marker = NONRULE_PREFREEZE
    else:
        T = load_transition(frozen(ctx, ctx.layout.transition(cell, PRIMARY_SEED, "full"), FROZEN_RULES))
        tables = {"fit": frozen_latent_table(ctx, cell, PRIMARY_SEED, "full", "train", FROZEN_RULES),
                  "eval": frozen_latent_table(ctx, cell, PRIMARY_SEED, "full", split, FROZEN_RULES)}
        gate_marker = FROZEN_RULES
    names = [f.name for f in transition_targets(ctx.registry)]
    gate = read_json(frozen(ctx, ctx.layout.crossfit(cell, PRIMARY_SEED) / "semantic_gate.json", gate_marker))
    passed = support_passed(gate)                    # either S13 report (PI FINAL 20261111-1951 item 2)
    cols = [j for j, n in enumerate(names) if n in passed and T.fitted[j]]
    Z = {k: apply_coordinates(T.coords, np.asarray(t.A, dtype=np.float64)) for k, t in tables.items()}
    codes = draws.codes([patients[s] for s in tables["eval"].sample_ids])
    model, _, model_heads = _encoder(ctx, cell)
    out: dict[str, Any] = {}
    for head in heads:
        rec: dict[str, Any] = {"targets": [names[j] for j in cols], "n_fit_rows": len(tables["fit"].sample_ids),
                               "n_eval_rows": len(tables["eval"].sample_ids), "fit_split": "train", "eval_split": split,
                               "null_seed": ds.NULL_SEED, "null_seed_source": "SPECIFICATION.md §13.5.3",
                               "n_subspaces_requested": int(cfg["n_subspaces"]),
                               "family": "F8" if head == CORE_HEAD else None}
        if not cols:
            out[head] = {**rec, "status": "NE", "reason": "no_target_passes_the_support_gates_and_is_fitted"}
            continue
        logit = {k: np.asarray(t.logits[:, t.heads.index(head)], dtype=np.float64) for k, t in tables.items()}
        W = T.W[:, cols]
        try:
            res = ds.decision_span_audit(Z["fit"], logit["fit"], Z["eval"], logit["eval"], W,
                                         n_subspaces=int(cfg["n_subspaces"]), seed=ds.NULL_SEED)
        except ValueError as exc:
            out[head] = {**rec, "status": "NE", "reason": str(exc)}
            continue
        yhat = ds.span_predictions(Z["fit"], logit["fit"], Z["eval"], W)
        reps = np.array([ds.weighted_r2(logit["eval"], yhat, draws.counts[b, codes].astype(np.float64))
                         for b in range(draws.replicates)])
        iv = percentile_interval(res.r2, reps)
        w = model.head.linear.weight[model_heads.index(head)].detach().double().numpy()
        w_z = ds.head_direction_in_z(T.coords.V, T.coords.sd, w[T.coords.keep])
        out[head] = {**rec, "status": "OK", **res.to_dict(), "eta": ds.eta_outside_span(w_z, W),
                     "interval": iv.to_dict(), "_interval": iv}
    write_json(ctx.layout.audits(cell, PRIMARY_SEED) / f"decision_span_{split}.json",
               {"cell": cell, "seed": PRIMARY_SEED, "split": split, "synthetic": ctx.synthetic,
                "heads": {h: {k: v for k, v in r.items() if k != "_interval"} for h, r in out.items()}})
    return out


# --- flip consistency (§10.5) ---------------------------------------------------------------------------------------

def _latent_pair(model, canv, norm: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    import torch

    from cxr_audit.extract.etm_passes import flip_canvas
    from cxr_audit.stageio.inputs import model_input

    plain, flipped = [], []
    with torch.no_grad():
        for i in range(0, len(canv), BATCH):
            x = model_input(canv.batch(i, i + BATCH), norm)
            plain.append(model.latent(x).double().numpy())
            flipped.append(model.latent(flip_canvas(x)).double().numpy())
    return np.concatenate(plain), np.concatenate(flipped)


def _paired_columns(names: Sequence[str], fitted: np.ndarray) -> tuple[list[int], list[str]]:
    """Fitted targets whose lateral partner (``left`` <-> ``right``) is fitted too; the unpaired ones listed."""

    pos = {names[j] for j in range(len(names)) if fitted[j]}
    keep, dropped = [], []
    for j, name in enumerate(names):
        if not fitted[j]:
            continue
        tokens = name.split("_")
        if ("left" in tokens or "right" in tokens) and \
                "_".join({"left": "right", "right": "left"}.get(t, t) for t in tokens) not in pos:
            dropped.append(name)
            continue
        keep.append(j)
    return keep, dropped


def _summary(values: Mapping[str, np.ndarray]) -> dict[str, Any]:
    out = {}
    for key, v in values.items():
        fin = v[np.isfinite(v)]
        out[key] = {"n": int(fin.size), "n_undefined": int(v.size - fin.size),
                    **({"mean": float(fin.mean()), "median": float(np.median(fin)),
                        "q25": float(np.quantile(fin, 0.25)), "q75": float(np.quantile(fin, 0.75)),
                        "max": float(fin.max())} if fin.size else {"mean": None, "median": None, "q25": None,
                                                                   "q75": None, "max": None})}
    return out


RESOLVED = ("absent", "present")


def _category(left: Sequence[Any], right: Sequence[Any]) -> list[str | None]:
    """``left``, ``right``, ``bilateral`` or ``none`` from two resolved side states; ``None`` (no category) when either
    side is ``uncertain`` or unavailable."""

    out: list[str | None] = []
    for a, b in zip(left, right, strict=True):
        if a not in RESOLVED or b not in RESOLVED:
            out.append(None)
        else:
            out.append("bilateral" if a == b == "present" else "left" if a == "present" else
                       "right" if b == "present" else "none")
    return out


def laterality_summary(plain: Sequence[str | None], flipped: Sequence[str | None]) -> dict[str, Any]:
    """The flip agreement over the images with a category both before and after flipping (§10.5)."""

    from cxr_audit.etm import core as etm

    eligible = [i for i, (p, f) in enumerate(zip(plain, flipped, strict=True)) if p is not None and f is not None]
    counts = {"n_total": len(plain), "n_eligible": len(eligible), "n_undefined": len(plain) - len(eligible),
              "n_unresolved_plain": sum(p is None for p in plain),
              "n_unresolved_flipped": sum(f is None for f in flipped)}
    if not eligible:
        return {"status": "NE", "reason": "no_image_has_resolved_side_states_before_and_after_flipping",
                "agreement": None, **counts}
    return {"status": "OK", "agreement": etm.laterality_agreement([flipped[i] for i in eligible],
                                                                  [plain[i] for i in eligible]), **counts}


def _laterality(ctx, cell: str, sel: Sequence[str], b: np.ndarray, b_flip: np.ndarray) -> dict[str, Any]:
    from cxr_audit.semtra import wedd
    from cxr_audit.stageio.freeze import LATERALITY_NOT_OBTAINED_REFS, run_outcome
    from cxr_audit.transition.decoders import SLOPE_ZERO, symbolic

    if run_outcome(ctx.root) == "ii":                # O17: the cut points are a NOT_OBTAINED rule product; never opened
        return {"status": "NOT_OBTAINED", "reason": ("laterality_category_agreement_needs_frozen_cut_points_which_"
                                                     "outcome_ii_does_not_obtain"),
                "decision_refs": [dict(r) for r in LATERALITY_NOT_OBTAINED_REFS]}
    path = ctx.layout.granules(cell, PRIMARY_SEED, CORE_HEAD) / "cut_points.json"
    cuts = read_json(frozen(ctx, path, FROZEN_RULES))["attributes"] if path.is_file() else {}
    sides = ("core_left", "core_right")
    zero = [s for s in sides if SLOPE_ZERO in ((cuts.get(s) or {}).get("reasons") or ())]
    if zero:                                         # K38: no reconstructed-Boolean states, a typed reason
        return {"status": "NE", "reason": SLOPE_ZERO, "features": zero}
    if not all(s in sel and s in cuts and cuts[s]["kind"] == "bool" and cuts[s]["predicates"] for s in sides):
        return {"status": "NE", "reason": "core_left_and_core_right_have_no_frozen_boolean_states"}
    states = {}
    for key, values in (("plain", b), ("flipped", b_flip)):              # frozen §9.5 decoder, then frozen states
        states[key] = _category(*(wedd.boolean_states(symbolic(cuts[s].get("decoder"), values[:, sel.index(s)]),
                                                      (cuts[s]["lower"], cuts[s]["upper"])) for s in sides))
    return {**laterality_summary(states["plain"], states["flipped"]),
            "states_from": path.relative_to(ctx.root).as_posix()}


def flip_diagnostic(ctx, cell: str, split: str) -> dict[str, Any]:
    """The flip defect, the invariance distance and the laterality agreement of the ridge transition and the ETM
    operator of one cell (seed 17) on the test canvases.

    Outcome-aware (O17). Under outcome (ii) the full transition is read through the record and the laterality-category
    agreement is NOT_OBTAINED with its decision references (:func:`_laterality`); ``cut_points.json`` is never opened,
    even when a partial one is present. The S15 outputs stay ``FROZEN.json``'s under both outcomes."""

    from cxr_audit.config import load_v4
    from cxr_audit.etm import core as etm
    from cxr_audit.stageio.freeze import NONRULE_PREFREEZE, bound_sha, run_outcome
    from cxr_audit.stageio.inputs import CacheAbsent, load_canvases
    from cxr_audit.transition.preprocess import apply_coordinates

    model, sha, _ = _encoder(ctx, cell)
    canv = load_canvases(ctx.layout, DATASET, split, synthetic_allowed=ctx.synthetic)
    A, A_flip = _latent_pair(model, canv, load_v4("models")["input"])
    t_marker = NONRULE_PREFREEZE if run_outcome(ctx.root) == "ii" else FROZEN_RULES
    T = load_transition(frozen(ctx, ctx.layout.transition(cell, PRIMARY_SEED, "full"), t_marker))
    names = [f.name for f in transition_targets(ctx.registry)]
    cols, dropped = _paired_columns(names, T.fitted)
    sel = [names[j] for j in cols]
    b, b_flip = T.predict_scores(A)[:, cols], T.predict_scores(A_flip)[:, cols]
    ridge_rows = etm.flip_defect(b_flip, b, sel) if cols else {}
    ridge = {"status": "OK" if cols else "NE", "reason": "" if cols else "no_fitted_target", "targets": sel,
             "dropped_unpaired": dropped, "statistics": _summary(ridge_rows),
             "laterality": _laterality(ctx, cell, sel, b, b_flip)}
    columns = {f"ridge_{k}": v for k, v in ridge_rows.items()}
    etm_json = ctx.layout.etm(cell, PRIMARY_SEED) / "etm.json"
    sel_etm = read_json(frozen(ctx, etm_json, FROZEN))["selection"]
    gamma = sel_etm.get("gamma")
    etm_pair, etm_rec = None, None
    if gamma is None:                        # scientifically inestimable: typed NE with its S15 evidence
        etm_rec = {"status": "NE", "reason": "S15 selected no gamma: " + ", ".join(sel_etm.get("reasons") or []),
                   "evidence": {"etm_json": etm_json.relative_to(ctx.root).as_posix(),
                                "etm_json_sha256": bound_sha(ctx, etm_json, FROZEN),
                                "selection_reasons": list(sel_etm.get("reasons") or [])}}
    else:
        try:
            etm_canv = load_canvases(ctx.layout, DATASET, split, synthetic_allowed=ctx.synthetic, etm=True)
        except CacheAbsent as exc:           # the one pending condition; integrity failures propagate
            if not ctx.synthetic:
                raise ContractError(f"S17 flip diagnostic refused for {cell}: {exc}") from None
            etm_rec = {"status": "PENDING", "reason": str(exc)}
        else:
            order = etm_canv.index(list(canv.sample_ids))
            etm_pair = tuple(a[order] for a in _latent_pair(model, etm_canv, load_v4("models")["input"]))
    if etm_pair is not None:
        with np.load(frozen(ctx, ctx.layout.etm(cell, PRIMARY_SEED) / "operators.npz", FROZEN)) as ops:
            U = ops[f"U_gamma_{float(gamma):g}"]

        def project(a: np.ndarray) -> np.ndarray:
            Z = apply_coordinates(T.coords, a)
            return (np.column_stack([Z, np.ones(Z.shape[0])]) @ U.T)[:, :len(ETM_COORDINATES)]

        etm_rows = etm.flip_defect(project(etm_pair[1]), project(etm_pair[0]), ETM_COORDINATES)
        etm_rec = {"status": "OK", "gamma": float(gamma), "coordinates": list(ETM_COORDINATES),
                   "statistics": _summary(etm_rows),
                   "laterality": {"status": "NE", "reason": "the ETM coordinates hold no laterality target"}}
        columns.update({f"etm_{k}": v for k, v in etm_rows.items()})
    path = ctx.layout.audits(cell, PRIMARY_SEED) / f"flip_{split}.parquet"
    if columns:
        write_frame(path, list(canv.sample_ids), columns,
                    {"class": "restricted", "cell": cell, "seed": PRIMARY_SEED, "split": split})
    report = {"cell": cell, "seed": PRIMARY_SEED, "split": split, "checkpoint_sha256": sha,
              "n_images": len(canv.sample_ids), "flip": "horizontal_canvas_flip", "ridge": ridge, "etm": etm_rec,
              "complete": etm_rec["status"] != "PENDING",
              "per_image": path.relative_to(ctx.root).as_posix() if columns else None, "synthetic": ctx.synthetic}
    write_json(ctx.layout.audits(cell, PRIMARY_SEED) / f"flip_{split}.json", report)
    return report
