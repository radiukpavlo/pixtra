"""The SPECIFICATION.md §11.7 stability outputs of S14: the seed-stability comparison and the refit bootstrap.

Both land in the seed-17 core rulebook folder (``rules/<cell>/seed17/Y_pcgr_core/``) and are bound by
``FROZEN_RULES.json`` (:func:`cxr_audit.stageio.freeze.stability_items`), whose checks recompute them from bound files
(Codex review of 435d1c6, finding 2: a declared value is never evidence).

* :func:`seed_stability` (``rule-discovery --cell <cell> --seed-stability``) writes ``seed_stability.json``: the core
  rulebook of every stability seed of the cell (``configs/v4/rules.yaml`` ``substrate.stability_seeds``; the other
  ``SYNTHETIC_RUN.json`` seeds in a synthetic run) against seed 17's, by exact and relaxed rule-set Jaccard
  (:func:`cxr_audit.semtra.production_rules.rule_set_jaccard`), rule count and ladder composition. Every compared
  rulebook is recorded with its hash. The freeze recomputes the whole record from the bound rulebooks.
* :func:`refit_bootstrap` (``rule-discovery --refit-bootstrap``) writes ``refit_bootstrap.json``: the 200-replicate
  downstream refit bootstrap of the primary core rulebook (``scope.companions.cell``, seed 17). Replicate ``b`` draws
  the train patients of the discovery anchors with replacement (:func:`cxr_audit.eval.bootstrap.make_draws` with the
  frozen bootstrap seed); every train row of a drawn patient enters once per draw with its patient key and outer fold.
  With the encoders frozen (the S11 train latents are fixed), it refits the target transforms and coordinates, the
  five cross-fitted transitions with the out-of-fold ``B-hat^cf``, and the full-train transition with its five
  encoder-conditional mappers ``t_f`` (§9.3, §11.4); then the whole S14 chain of
  :func:`cxr_audit.semtra.discovery.discover`: state thresholds, WEDD with its stability gates, snapping, the
  candidate ladder and the list learner. Every replicate's ordered rules are stored; the frozen rulebook is compared
  with each by exact and relaxed Jaccard, rule count and ladder composition, and every frozen rule gets its exact and
  relaxed recurrence. The freeze recomputes all of these from the stored rules, checks the replicate inventory
  (exactly one entry per replicate), the input hashes and fingerprint, and refits one replicate chosen by the
  fingerprint to confirm its stored rules. The record also carries the producer read history of its eleven
  ``train`` latent reads of six distinct tables, each fold table twice (R2; ``freeze.producer_read``), which the
  freeze compares with its inventory; it is outside the fingerprint, so the replicate inventory is unchanged.

Implementation readings (to confirm; listed in the coordination request):

* The "thresholds" of the §11.7 refit list are the §11.3 state thresholds. The cross-fitted decisions ``d^cf`` come
  from the frozen encoders at thresholds fitted on ``validation_select`` (§8.4), which a train resample does not touch,
  so they stay fixed. So do the S13 eligible antecedents, the D38 exclusions, the rule policy and the R27 constants:
  the refit list names no gate.
* Transitions are refitted for the antecedent targets only. Coordinates depend on ``A`` alone, and each target's
  scaling, lambda and ridge on its own column, so this equals the all-target refit on those columns. Before any
  replicate, the refit of the original sample must reproduce the frozen ``rulebook.json`` byte for byte; otherwise the
  bootstrap refuses, because it would not measure the frozen procedure.
* A replicate whose refit raises a numerical or data error (a degenerate resample) is invalid and recorded with its
  error. With fewer than 95 % valid replicates (``eval.bootstrap.MIN_VALID_FRACTION``) the result is ``NE`` with that
  reason. The CLI has no replicate option: the 100-replicate reduction of §11.7 needs a recorded prespecified decision
  and is refused by the freeze.
* Power cuts (SOP-01): every finished replicate is written once to ``refit_bootstrap.parts/<fingerprint>/``, one
  directory per input fingerprint (Codex review of e766f86, finding 3). A rerun reuses only the verified parts of its
  own fingerprint and refits the rest. Every existing part is fully validated (:func:`check_entry`) before anything is
  written, and an invalid or foreign file in the rerun's own directory stops it with the tree unchanged (Codex review
  of 4ce663c, finding 3). A part is never overwritten; other attempts' directories are never touched; every file is
  written through a temporary file of its own fresh name, so the bytes of an interrupted write (``*.tmp``,
  ``*.partial``) are kept, never reused or removed (finding 2); a replaced summary is first kept byte for byte under
  ``refit_bootstrap.parts/superseded/`` and the new one is published in one rename. ``--workers`` runs replicates in
  parallel spawned processes; the result does not depend on it.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from cxr_audit.stageio.common import CORE_HEAD, PRIMARY_SEED
from cxr_audit.stageio.contract import ContractError
from cxr_audit.stageio.layout import FOLDS, jsonable, read_json, write_json

SEED_STABILITY = "seed_stability.json"
REFIT_BOOTSTRAP = "refit_bootstrap.json"
PARTS = "refit_bootstrap.parts"
SUPERSEDED = "superseded"
PART_NAME = re.compile(r"^rep-(\d{4})\.json$")
RELAXED_MATCH = "same_consequent_same_features_overlapping_value_sets"
RULE_KEYS = ("predicates", "consequent", "level", "is_default")
RAW_KEYS = ("replicate", "status", "n_patients", "n_rows", "n_anchors", "rules", "error")
REFITTED = ("target transforms and A coordinates", "cross-fitted transitions T_k and the out-of-fold B-hat^cf",
            "full-train transition and the five encoder-conditional mappers t_f", "state thresholds",
            "WEDD cut-points with the bootstrap and per-object stability gates", "snapping",
            "candidate ladder and ordered list learner")
FIXED = ("encoders (the S11 train latents)", "cross-fitted decisions d^cf (thresholds fitted on validation_select)",
         "S13 eligible antecedents", "D38 exclusions", "rule policy and R27 constants")
RESAMPLING = ("patient clusters of the discovery anchors with replacement (eval.bootstrap.make_draws); every train "
              "row of a drawn patient once per draw, with its patient key and outer fold")


def normalized(obj: Any) -> Any:
    """``obj`` as ``write_json`` stores it and ``read_json`` returns it (for comparing with a recomputation)."""

    return json.loads(json.dumps(jsonable(obj), sort_keys=True, allow_nan=False))


def _sha(path: Path) -> str:
    from cxr_audit.provenance.hashing import sha256_file

    return sha256_file(path)


def _rel(ctx, path: Path) -> str:
    return path.relative_to(ctx.root).as_posix()


def _finite(x: float) -> float | None:
    return float(x) if math.isfinite(x) else None


def _levels(rb) -> list[str]:
    return [name for name, _, _ in rb.policy.ladder]


def ladder_levels(rules, levels: Sequence[str]) -> dict[str, int]:
    """Non-default rules per ladder level (every level of the policy ladder, zero-filled)."""

    out = {lv: 0 for lv in levels}
    for r in rules:
        if not r.is_default:
            out[str(r.level)] = out.get(str(r.level), 0) + 1
    return out


def _core_rulebook_path(ctx, cell: str, seed: int) -> Path:
    from cxr_audit.stageio.fitting import rulebook_dirs

    return rulebook_dirs(ctx, cell, seed, CORE_HEAD)[0] / "rulebook.json"


# --- seed stability -------------------------------------------------------------------------------------------------

def _core_book(ctx, cell: str, seed: int):
    from cxr_audit.semtra.routes import rulebook_from_dict

    path = _core_rulebook_path(ctx, cell, seed)
    if not path.is_file():
        raise ContractError(f"{_rel(ctx, path)} does not exist: run rule-discovery --cell {cell} --seed {seed} first "
                            "(SPEC §11.7 seed stability)")
    rb = rulebook_from_dict(read_json(path))
    if rb.head != CORE_HEAD or rb.consequent_kind != "d_model" or rb.certification is not None:
        raise ContractError(f"{_rel(ctx, path)} is not an uncertified d_model rulebook of {CORE_HEAD}")
    return path, rb


def compare_seeds(ctx, cell: str, seeds: Sequence[int]) -> dict[str, Any]:
    """The §11.7 seed-stability record of ``cell``: each stability seed's core rulebook against seed 17's."""

    from cxr_audit.semtra.production_rules import rule_set_jaccard

    ref_path, ref = _core_book(ctx, cell, PRIMARY_SEED)
    levels = _levels(ref)
    comps: dict[str, Any] = {}
    for seed in seeds:
        path, rb = _core_book(ctx, cell, int(seed))
        exact, relaxed = rule_set_jaccard(ref, rb), rule_set_jaccard(ref, rb, relaxed=True)
        defined = math.isfinite(exact)
        comps[str(int(seed))] = {
            "rulebook": _rel(ctx, path), "rulebook_sha256": _sha(path), "n_rules": len(rb.rules) - 1,
            "ladder_levels": ladder_levels(rb.rules, levels), "default_consequent": rb.rules[-1].consequent,
            "jaccard_exact": _finite(exact), "jaccard_relaxed": _finite(relaxed), "status": "OK" if defined else "NE",
            "reason": "" if defined else "neither rulebook holds a non-default rule, so the rule-set Jaccard is undefined"}
    exact = [c["jaccard_exact"] for c in comps.values() if c["jaccard_exact"] is not None]
    relaxed = [c["jaccard_relaxed"] for c in comps.values() if c["jaccard_relaxed"] is not None]
    counts = [c["n_rules"] for c in comps.values()]
    return {"stage": "S14", "analysis": "seed_stability", "spec": "SPECIFICATION.md §11.7", "cell": cell,
            "head": CORE_HEAD, "reference_seed": PRIMARY_SEED, "seeds": [int(s) for s in seeds],
            "reference": {"rulebook": _rel(ctx, ref_path), "rulebook_sha256": _sha(ref_path),
                          "n_rules": len(ref.rules) - 1, "ladder_levels": ladder_levels(ref.rules, levels),
                          "default_consequent": ref.rules[-1].consequent},
            "comparisons": comps, "relaxed_match": RELAXED_MATCH,
            "summary": {"jaccard_exact_mean": float(np.mean(exact)) if exact else None,
                        "jaccard_relaxed_mean": float(np.mean(relaxed)) if relaxed else None,
                        "n_rules_min": min(counts) if counts else None, "n_rules_max": max(counts) if counts else None,
                        "undefined": sum(c["status"] != "OK" for c in comps.values())},
            "synthetic": bool(ctx.synthetic)}


def stability_seeds(ctx, cell: str) -> list[int]:
    """The stability seeds of ``cell`` in the planned scope (every seed but 17)."""

    from cxr_audit.stageio.freeze import planned_scope

    scope = planned_scope(ctx)
    if cell not in scope.seeds:
        raise ContractError(f"{cell} is not a planned cell ({scope.source})")
    seeds = [s for s in scope.seeds[cell] if s != PRIMARY_SEED]
    if not seeds:
        raise ContractError(f"{cell} has no stability seeds in {scope.source} (SPEC §11.7: factorial core cells only)")
    return seeds


def seed_stability(ctx, cell: str) -> dict[str, Any]:
    """Write ``seed_stability.json`` of ``cell`` (see the module docstring)."""

    from cxr_audit.provenance.gating import FROZEN_RULES
    from cxr_audit.stageio.freeze import refuse_after

    refuse_after(ctx, FROZEN_RULES, "S14 seed stability")
    record = compare_seeds(ctx, cell, stability_seeds(ctx, cell))
    path = write_json(_core_rulebook_path(ctx, cell, PRIMARY_SEED).parent / SEED_STABILITY, record)
    return {"stage": "S14", "analysis": "seed_stability", "cell": cell, "path": _rel(ctx, path),
            "seeds": record["seeds"], "summary": record["summary"]}


# --- refit bootstrap ------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class RefitInputs:
    """What every replicate refits from: the frozen train latents, the antecedent targets and the fixed chain."""

    specs: tuple[tuple[str, str, str | None, str | None], ...]   # (name, kind, display name, display unit)
    transforms: tuple[str, ...]
    kinds: tuple[str, ...]
    A_full: np.ndarray
    A_cf: Mapping[int, np.ndarray]
    B: np.ndarray
    M: np.ndarray
    patients: np.ndarray
    folds: np.ndarray
    anchors: np.ndarray
    d: np.ndarray
    settings: Any                                                # semtra.discovery.ChainSettings
    metadata: Mapping[str, Any]
    decoders: tuple[Mapping[str, Any] | None, ...] = ()          # S12 §9.5 decoder spec per antecedent target

    @property
    def n(self) -> int:
        return int(self.anchors.size)


def refit_decoder(spec: Mapping[str, Any] | None, scores: np.ndarray, B: np.ndarray, M: np.ndarray,
                  anchors: np.ndarray) -> Mapping[str, Any] | None:
    """The decoder of one antecedent in a downstream refit: a Boolean's calibrator is refitted on the refit's own
    out-of-fold scores of its anchors with an observed reference (§9.5 fits it with the transition); the domain
    decoders have no fitted value and stay as S12 recorded them."""

    from cxr_audit.transition.decoders import fit_calibrator

    if spec is None or spec["rule"] != "logistic":
        return spec
    rows = anchors & M & np.isfinite(scores)
    cal = fit_calibrator(scores[rows], B[rows])
    return {"rule": "logistic", "a": cal["a"], "b": cal["b"], "calibrator_status": cal["status"]}


def refit_rulebook(inp: RefitInputs, idx: np.ndarray):
    """The rulebook of one downstream refit on the train rows ``idx`` (repeats allowed), encoders frozen."""

    from cxr_audit.semtra.discovery import Attribute, discover
    from cxr_audit.transition.ridge import fit_transitions

    idx = np.asarray(idx, dtype=np.int64)
    attrs = []
    if inp.specs:
        A = inp.A_full[idx]
        ts = fit_transitions(A, {k: a[idx] for k, a in inp.A_cf.items()}, inp.B[idx], inp.M[idx], inp.patients[idx],
                             inp.folds[idx], inp.kinds, transforms=list(inp.transforms))
        final = ts.full.predict_scores(A)
        mappers = [ts.encoder_conditional[k].predict_scores(A) for k in sorted(ts.encoder_conditional)]
        for j, (name, kind, display_name, display_unit) in enumerate(inp.specs):
            spec = refit_decoder(inp.decoders[j] if inp.decoders else None, ts.bhat_cf[:, j], inp.B[idx, j],
                                 inp.M[idx, j], inp.anchors[idx])
            attrs.append(Attribute(name, kind, display_name, display_unit, ts.bhat_cf[:, j], inp.B[idx, j],
                                   inp.M[idx, j], final[:, j], np.column_stack([m[:, j] for m in mappers]), spec))
    return discover(attrs, rows=np.ones(idx.size, dtype=bool), anchors=inp.anchors[idx], folds=inp.folds[idx],
                    d=inp.d[idx], settings=inp.settings, metadata=inp.metadata).rulebook


def refit_inputs(ctx, cell: str, seed: int = PRIMARY_SEED, head: str = CORE_HEAD,
                 receipts: list[dict[str, Any]] | None = None) -> RefitInputs:
    """The S14 chain inputs of one primary rulebook exactly as ``rule_discovery_stage`` built them, plus the S11 train
    latents of the six encoders; ``receipts`` collects the producer read records of the latent reads in read order (R2,
    ``fitting._latents``): the five out-of-fold decision tables, then the six train tables."""

    from cxr_audit.config import load_v4
    from cxr_audit.stageio.common import DATASET, read_frame
    from cxr_audit.stageio.contract import read_allocations, read_b_table
    from cxr_audit.stageio.fitting import (
        _aligned,
        _gate_path,
        _latents,
        antecedent_features,
        chain_settings,
        discovery_constants,
        discovery_metadata,
        head_exclusions,
        oof_decisions,
        receipt_decoders,
    )

    rules_cfg = load_v4("rules")
    thresholds = read_json(ctx.layout.thresholds(cell, seed))["fits"]
    gate = read_json(_gate_path(ctx, cell, seed))
    ids = read_frame(ctx.layout.reconstructed(cell, seed, "train_oof"))["sample_id"].tolist()
    alloc = read_allocations(ctx.layout, allow_synthetic=ctx.synthetic).rows(ids)
    d = oof_decisions(ctx, cell, seed, ids, alloc.outer_fold, head, thresholds, receipts=receipts)
    excl, _ = head_exclusions(ctx, head)
    feats = antecedent_features(ctx, gate["eligible_ranked"], head)
    names = [f.name for f in feats]
    tables = _latents(ctx, cell, seed, "train", receipts=receipts)
    n = len(ids)
    if names:
        B = read_b_table(ctx.layout, DATASET, ["train"], allow_synthetic=ctx.synthetic,
                         registry=ctx.registry).select(names).rows(ids)
        values, mask, kinds = np.asarray(B.values, dtype=np.float64), np.asarray(B.M, dtype=bool), tuple(B.kinds)
    else:
        values, mask, kinds = np.zeros((n, 0)), np.zeros((n, 0), dtype=bool), ()
    return RefitInputs(
        specs=tuple((f.name, f.kind, f.display_name, f.display_unit) for f in feats),
        transforms=tuple(ctx.registry[nm].target_transform for nm in names), kinds=kinds,
        A_full=_aligned(tables["full"], ids), A_cf={k: _aligned(tables[f"fold{k}"], ids) for k in FOLDS},
        B=values, M=mask, patients=np.asarray(alloc.patient_ids), folds=np.asarray(alloc.outer_fold),
        anchors=np.asarray(alloc.anchor, dtype=bool), d=np.asarray(d, dtype=int),
        settings=chain_settings(rules_cfg, head, excl, discovery_constants(rules_cfg)),
        metadata=discovery_metadata(ctx, cell, seed),
        decoders=tuple(receipt_decoders(ctx, cell, seed)[nm] for nm in names) if names else ())


def patient_rows(inp: RefitInputs, replicates: int, seed: int):
    """(patient draws over the discovery anchors, the train rows of each drawn patient) of the cluster resample."""

    from cxr_audit.eval.bootstrap import make_draws

    draws = make_draws(inp.patients[inp.anchors], replicates, seed)
    if draws.n_patients != int(inp.anchors.sum()):
        raise ContractError("a train patient has more than one discovery anchor")
    codes = draws.codes(inp.patients)              # every train row's patient has a discovery anchor (S13)
    order = np.argsort(codes, kind="stable")
    bounds = np.searchsorted(codes[order], np.arange(draws.n_patients + 1))
    return draws, [order[bounds[i]:bounds[i + 1]] for i in range(draws.n_patients)]


def replicate_rows(counts: np.ndarray, rows: Sequence[np.ndarray]) -> np.ndarray:
    """The train rows of one replicate: each drawn patient's rows once per draw, patients in key order."""

    picks = np.repeat(np.arange(len(rows)), counts)
    return np.concatenate([rows[i] for i in picks]) if picks.size else np.zeros(0, dtype=np.int64)


def rule_records(rb) -> list[dict[str, Any]]:
    """The ordered rules of a rulebook as its ``rulebook.json`` stores them (predicates, consequent, level, default)."""

    return [{k: r[k] for k in RULE_KEYS} for r in normalized(rb.to_dict())["rules"]]


_WORK: dict[str, Any] = {}


def run_replicate(inp: RefitInputs, draws, rows, b: int) -> dict[str, Any]:
    """One replicate's raw entry: its resample sizes and ordered rules, or the error of a degenerate resample."""

    counts = draws.counts[b]
    idx = replicate_rows(counts, rows)
    out: dict[str, Any] = {"replicate": int(b), "n_patients": int((counts > 0).sum()), "n_rows": int(idx.size),
                           "n_anchors": int(inp.anchors[idx].sum())}
    try:
        rb = refit_rulebook(inp, idx)
    except ContractError:
        raise
    except (ValueError, ArithmeticError) as exc:                  # numpy's LinAlgError is a ValueError
        return {**out, "status": "FAILED", "error": f"{type(exc).__name__}: {exc}"}
    return {**out, "status": "OK", "rules": rule_records(rb)}


def _init_worker(inputs: RefitInputs, draws, rows) -> None:
    _WORK.update(inputs=inputs, draws=draws, rows=rows)


def _worker(b: int) -> dict[str, Any]:
    return run_replicate(_WORK["inputs"], _WORK["draws"], _WORK["rows"], b)


def _run_replicates(todo: Sequence[int], workers: int, store: Callable[[dict[str, Any]], None]) -> None:
    """Replicates in this process, or in ``workers`` spawned processes (never fork: the parent holds BLAS threads)."""

    if workers <= 1 or len(todo) <= 1:
        for b in todo:
            store(_worker(b))
        return
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    args = (_WORK["inputs"], _WORK["draws"], _WORK["rows"])
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=_init_worker, initargs=args) as pool:
        for result in pool.map(_worker, todo):
            store(result)


def _dist(values: Sequence[float | None]) -> dict[str, Any]:
    x = np.array([v for v in values if v is not None], dtype=np.float64)
    out: dict[str, Any] = {"n": int(x.size), "undefined": len(values) - int(x.size)}
    if x.size:
        out.update({"mean": float(x.mean()), "sd": float(x.std(ddof=1)) if x.size > 1 else None,
                    "median": float(np.median(x)), "p2_5": float(np.percentile(x, 2.5)),
                    "p97_5": float(np.percentile(x, 97.5)), "min": float(x.min()), "max": float(x.max())})
    return out


def _raw(entry: Mapping[str, Any]) -> dict[str, Any]:
    return {k: entry[k] for k in RAW_KEYS if k in entry}


COUNT_KEYS = ("n_patients", "n_rows", "n_anchors")
INTERRUPTED = (".tmp", ".partial")


def _typed_rule(r: Any) -> bool:
    if not isinstance(r, Mapping) or sorted(r) != sorted(RULE_KEYS) or type(r["is_default"]) is not bool \
            or type(r["consequent"]) is not int or not (r["level"] is None or isinstance(r["level"], str)):
        return False
    preds = r["predicates"]
    return isinstance(preds, list) and (not preds) == r["is_default"] and all(
        isinstance(p, Mapping) and isinstance(p.get("feature"), str) and isinstance(p.get("op"), str) and "value" in p
        for p in preds)


def check_entry(raw: Mapping[str, Any], replicates: int) -> list | None:
    """Every check a replicate entry passes before it is reused or summarized (Codex review of 4ce663c, finding 3): an
    integer replicate index in range (never a Boolean or a float), non-negative integer counts, and either status OK
    with a typed, ordered rule list ending with the default rule, parsed by ``Rule.from_dict``, or status FAILED with
    its error. Returns the parsed rules (``None`` for FAILED); raises :class:`ContractError` otherwise."""

    from cxr_audit.semtra.production_rules import Rule

    b = raw.get("replicate")
    if type(b) is not int or not 0 <= b < replicates:
        raise ContractError(f"replicate {b!r}: not an integer replicate index 0-{replicates - 1}")
    bad = [k for k in COUNT_KEYS if type(raw.get(k)) is not int or raw[k] < 0]
    if bad:
        raise ContractError(f"replicate {b}: {bad} are not non-negative integer counts")
    if raw.get("status") == "OK":
        records = raw.get("rules")
        if not isinstance(records, list) or not records:
            raise ContractError(f"replicate {b}: its rules are not an ordered list ending with the default rule")
        if not all(_typed_rule(r) for r in records):
            raise ContractError(f"replicate {b}: its rules are not typed rule records ({list(RULE_KEYS)})")
        try:
            rules = [Rule.from_dict(r) for r in records]
        except (TypeError, KeyError, ValueError, AttributeError) as exc:
            raise ContractError(f"replicate {b}: its rules do not parse ({type(exc).__name__}: {exc})") from exc
        if not rules[-1].is_default or any(r.is_default for r in rules[:-1]):
            raise ContractError(f"replicate {b}: its rules are not an ordered list ending with the default rule")
        return rules
    if raw.get("status") == "FAILED" and isinstance(raw.get("error"), str) and raw["error"].strip():
        return None
    raise ContractError(f"replicate {b}: an entry is OK with its rules or FAILED with its error")


def _json_bytes(obj: Any) -> bytes:
    return (json.dumps(jsonable(obj), indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def _publish_bytes(path: Path, data: bytes) -> Path:
    """Write ``data`` at ``path`` through a fsynced temporary file of its own fresh name and one rename, so an earlier
    interrupted write (whatever its name) is never reused, overwritten or removed (Codex review of 4ce663c, finding 2)."""

    import uuid

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.partial")
    with open(tmp, "xb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return path


def summarize(final, entries: Sequence[Mapping[str, Any]], replicates: int) -> dict[str, Any]:
    """Every statistic of the refit bootstrap, computed from the frozen rulebook ``final`` and the replicates' raw
    entries alone (so the freeze can recompute it from the stored record)."""

    from cxr_audit.eval.bootstrap import MIN_VALID_FRACTION
    from cxr_audit.semtra.production_rules import relaxed_match, rule_set_jaccard

    ids = [e.get("replicate") for e in entries]
    if not all(isinstance(v, int) and not isinstance(v, bool) for v in ids) or sorted(ids) != list(range(replicates)):
        raise ContractError(f"the refit bootstrap needs exactly one entry per replicate 0-{replicates - 1}")
    levels = _levels(final)
    per, books = [], []
    for e in sorted(entries, key=lambda e: e["replicate"]):
        raw = _raw(e)
        rules = check_entry(raw, replicates)
        if rules is not None:
            books.append(rules)
            per.append({**raw, "n_rules": len(rules) - 1, "jaccard_exact": _finite(rule_set_jaccard(final, rules)),
                        "jaccard_relaxed": _finite(rule_set_jaccard(final, rules, relaxed=True)),
                        "ladder_levels": ladder_levels(rules, levels), "default_consequent": rules[-1].consequent})
        else:
            per.append(raw)
    ok = [e for e in per if e["status"] == "OK"]
    need = math.ceil(MIN_VALID_FRACTION * replicates)
    status = "OK" if len(ok) >= need else "NE"
    rules = []
    for i, rule in enumerate(final.rules):
        if rule.is_default:
            continue
        exact = sum(any(r.key == rule.key for r in rb if not r.is_default) for rb in books)
        relaxed = sum(any(relaxed_match(rule, r) for r in rb if not r.is_default) for rb in books)
        rules.append({"index": i, "names": list(rule.names), "consequent": rule.consequent, "level": rule.level,
                      "n_exact": exact, "recurrence_exact": exact / len(books) if books else None,
                      "n_relaxed": relaxed, "recurrence_relaxed": relaxed / len(books) if books else None})
    counts: dict[str, int] = {}
    for e in ok:
        counts[str(e["n_rules"])] = counts.get(str(e["n_rules"]), 0) + 1
    return normalized({
        "status": status,
        "reason": "" if status == "OK" else (f"only {len(ok)} of {replicates} replicates refitted; at least {need} "
                                             f"({MIN_VALID_FRACTION:.0%}) valid replicates are required"),
        "min_valid_fraction": MIN_VALID_FRACTION, "n_valid": len(ok), "n_failed": len(per) - len(ok),
        "jaccard_to_final": {"exact": _dist([e["jaccard_exact"] for e in ok]),
                             "relaxed": _dist([e["jaccard_relaxed"] for e in ok]), "relaxed_match": RELAXED_MATCH},
        "n_rules": {"final": len(final.rules) - 1, **_dist([float(e["n_rules"]) for e in ok]),
                    "counts": dict(sorted(counts.items(), key=lambda kv: int(kv[0])))},
        "ladder_levels": {"final": ladder_levels(final.rules, levels),
                          "mean": {lv: float(np.mean([e["ladder_levels"].get(lv, 0) for e in ok])) if ok else None
                                   for lv in levels}},
        "rules": rules, "per_replicate": per})


STATS_KEYS = ("status", "reason", "min_valid_fraction", "n_valid", "n_failed", "jaccard_to_final", "n_rules",
              "ladder_levels", "rules", "per_replicate")


def bootstrap_inputs(ctx, cell: str) -> dict[str, str]:
    """The run-root files the refit bootstrap reads, with their hashes (recorded, and re-verified by the freeze)."""

    from cxr_audit.stageio.freeze import FITS, receipts_of

    rdir = _core_rulebook_path(ctx, cell, PRIMARY_SEED).parent
    paths = [rdir / "rulebook.json", rdir / "discovery.json", *receipts_of(ctx, cell, PRIMARY_SEED),
             ctx.layout.reconstructed(cell, PRIMARY_SEED, "train_oof"),
             *(ctx.layout.latent(cell, PRIMARY_SEED, f, "train") for f in FITS)]
    missing = [_rel(ctx, p) for p in paths if not p.is_file()]
    if missing:
        raise ContractError(f"the refit bootstrap needs {missing}: run S11-S14 of {cell} seed 17 first")
    return {_rel(ctx, p): _sha(p) for p in paths}


def fingerprint_of(inputs: Mapping[str, str], replicates: int, seed: int, antecedents: Sequence[str]) -> str:
    from cxr_audit.provenance.hashing import sha256_json

    return sha256_json({"inputs": dict(inputs), "replicates": int(replicates), "bootstrap_seed": int(seed),
                        "antecedents": list(antecedents)})


def audit_replicate(fingerprint: str, replicates: int) -> int:
    """The replicate the freeze refits again, chosen by the record's fingerprint (no free choice by the producer)."""

    return int(fingerprint[:12], 16) % replicates


def attempt_parts(ctx, attempt: Path, fingerprint: str, replicates: int) -> dict[int, dict[str, Any]]:
    """The verified parts of the attempt with this fingerprint, every one fully checked (:func:`check_entry`, its
    fingerprint and its file name) before the caller writes anything. Any other file in the directory (a part of other
    inputs, an unreadable, truncated or malformed part, a wrong index or type, an unknown name) stops the run with the
    tree unchanged, and the file is kept as it is. Interrupted writes (``*.tmp``, ``*.partial``) are kept untouched and
    never read as parts."""

    parts: dict[int, dict[str, Any]] = {}
    for path in sorted(attempt.iterdir()) if attempt.is_dir() else ():
        if path.name.endswith(INTERRUPTED):
            continue
        m = PART_NAME.match(path.name)
        try:
            p = read_json(path) if m and path.is_file() else None
            if not (isinstance(p, Mapping) and p.get("fingerprint") == fingerprint
                    and type(p.get("replicate")) is int and p["replicate"] == int(m.group(1))):
                raise ContractError("not a part of this attempt under its own name")
            check_entry(_raw(p), replicates)
        except (OSError, ValueError) as exc:          # ContractError is a ValueError
            raise ContractError(f"{_rel(ctx, path)} is not a verified replicate part of this refit bootstrap attempt "
                                f"({exc}); it is kept as it is and nothing was written (inspect it, or move it out of "
                                "the attempt directory to refit that replicate)") from exc
        parts[p["replicate"]] = _raw(p)
    return parts


def publish_summary(ctx, path: Path, record: Mapping[str, Any]) -> Path:
    """Publish ``record`` at ``path`` in one rename. A different earlier summary is first kept byte for byte under
    ``refit_bootstrap.parts/superseded/`` (named by its hash), never overwritten or lost."""

    from cxr_audit.provenance.hashing import sha256_bytes

    text = _json_bytes(record)
    if path.is_file():
        old = path.read_bytes()
        if old == text:
            return path
        keep = path.parent / PARTS / SUPERSEDED / f"{path.stem}.{sha256_bytes(old)}.json"
        if not keep.is_file():
            _publish_bytes(keep, old)
        elif keep.read_bytes() != old:
            raise ContractError(f"{_rel(ctx, keep)} differs from the summary it should keep; nothing was published")
    return _publish_bytes(path, text)


def primary_cell() -> str:
    from cxr_audit.config import load_v4

    return str(load_v4("rules")["scope"]["companions"]["cell"])


def refit_bootstrap(ctx, *, workers: int = 1, replicates: int | None = None) -> dict[str, Any]:
    """Write ``refit_bootstrap.json`` of the primary core rulebook (see the module docstring).

    ``replicates`` is for unit tests only; anything but 200 is refused by the freeze (never a silent reduction).
    """

    from cxr_audit.eval.bootstrap import SEED
    from cxr_audit.provenance.gating import FROZEN_RULES
    from cxr_audit.semtra.production_rules import render_json
    from cxr_audit.semtra.routes import rulebook_from_dict
    from cxr_audit.stageio.freeze import REFIT_REPLICATES, producer_record, refuse_after

    refuse_after(ctx, FROZEN_RULES, "S14 refit bootstrap")
    replicates = REFIT_REPLICATES if replicates is None else int(replicates)
    if replicates < 1 or int(workers) < 1:
        raise ContractError("the refit bootstrap needs at least one replicate and one worker")
    cell = primary_cell()
    book = _core_rulebook_path(ctx, cell, PRIMARY_SEED)
    inputs = bootstrap_inputs(ctx, cell)
    final = rulebook_from_dict(read_json(book))
    reads: list[dict[str, Any]] = []
    inp = refit_inputs(ctx, cell, receipts=reads)
    if render_json(refit_rulebook(inp, np.arange(inp.n))) != book.read_text(encoding="utf-8"):
        raise ContractError(f"the downstream refit of the original sample does not reproduce {cell} seed 17's frozen "
                            f"{CORE_HEAD} rulebook, so the refit bootstrap would not measure the frozen procedure")
    antecedents = [s[0] for s in inp.specs]
    fingerprint = fingerprint_of(inputs, replicates, SEED, antecedents)
    draws, rows = patient_rows(inp, replicates, SEED)
    attempt = book.parent / PARTS / fingerprint             # this input fingerprint's own, append-only directory
    parts = attempt_parts(ctx, attempt, fingerprint, replicates)
    reused = len(parts)

    def store(result: dict[str, Any]) -> None:
        path = attempt / f"rep-{result['replicate']:04d}.json"
        if path.exists():
            raise ContractError(f"{_rel(ctx, path)} appeared while the attempt ran; a part is never overwritten")
        _publish_bytes(path, _json_bytes({**result, "fingerprint": fingerprint}))
        parts[int(result["replicate"])] = _raw(normalized(result))

    _WORK.update(inputs=inp, draws=draws, rows=rows)
    try:
        _run_replicates([b for b in range(replicates) if b not in parts], int(workers), store)
    finally:
        _WORK.clear()
    stats = summarize(final, list(parts.values()), replicates)
    record = {"stage": "S14", "analysis": "refit_bootstrap", "spec": "SPECIFICATION.md §11.7", "cell": cell,
              "head": CORE_HEAD, "seed": PRIMARY_SEED, "rulebook": _rel(ctx, book),
              "rulebook_sha256": inputs[_rel(ctx, book)], "replicates": replicates, "bootstrap_seed": SEED,
              "resampling": RESAMPLING, "refitted": list(REFITTED), "fixed": list(FIXED), "inputs": inputs,
              "antecedents": antecedents, "fingerprint": fingerprint,
              "reproduction": {"status": "IDENTICAL", "detail": "the refit of the original sample reproduces the "
                                                                "frozen rulebook.json byte for byte"},
              "audit_replicate": audit_replicate(fingerprint, replicates),
              "n_patients": draws.n_patients, "n_rows": inp.n, "n_anchors": int(inp.anchors.sum()),
              "reused_parts": reused, **stats, "synthetic": bool(ctx.synthetic),
              "producer_receipts": producer_record("refit_bootstrap_inputs", reads)}
    path = publish_summary(ctx, book.parent / REFIT_BOOTSTRAP, record)
    return {"stage": "S14", "analysis": "refit_bootstrap", "cell": cell, "path": _rel(ctx, path),
            "replicates": replicates, "status": record["status"], "n_valid": record["n_valid"],
            "reused_parts": reused, "jaccard_exact_mean": record["jaccard_to_final"]["exact"].get("mean")}


def verify_refit_bootstrap(ctx, path: Path, cell: str, replicates: int, *, audit: bool = True) -> None:
    """The freeze check of ``refit_bootstrap.json``: identity, the replicate count, the bootstrap seed, the current
    input hashes and fingerprint, the reproduction claim, a complete replicate inventory and every statistic
    recomputed from the stored replicate rules; with ``audit``, also :func:`audit_refit_bootstrap`."""

    from cxr_audit.eval.bootstrap import SEED
    from cxr_audit.semtra.routes import rulebook_from_dict

    def require(ok: bool, message: str) -> None:
        if not ok:
            raise ContractError(message)

    r = read_json(path)
    for key, value in (("stage", "S14"), ("analysis", "refit_bootstrap"), ("cell", cell), ("head", CORE_HEAD),
                       ("seed", PRIMARY_SEED)):
        require(r.get(key) == value, f"{key} is {r.get(key)!r}, not {value!r}")
    book = _core_rulebook_path(ctx, cell, PRIMARY_SEED)
    require(r.get("rulebook") == _rel(ctx, book) and r.get("rulebook_sha256") == _sha(book),
            "the refit bootstrap is not of the frozen rulebook")
    require(r.get("replicates") == replicates, f"the refit bootstrap needs {replicates} replicates; the 100-replicate "
                                               "reduction is never taken silently")
    require(r.get("bootstrap_seed") == SEED, f"the refit bootstrap seed is not the frozen {SEED}")
    require(r.get("inputs") == bootstrap_inputs(ctx, cell), "the refit bootstrap's input files changed since it ran")
    antecedents = r.get("antecedents")
    require(isinstance(antecedents, list) and all(isinstance(a, str) for a in antecedents),
            "the refit bootstrap does not record its antecedent attributes")
    fingerprint = fingerprint_of(r["inputs"], replicates, SEED, antecedents)
    require(r.get("fingerprint") == fingerprint, "the refit bootstrap fingerprint does not match its inputs")
    require((r.get("reproduction") or {}).get("status") == "IDENTICAL",
            "the refit bootstrap does not show that it reproduces the frozen rulebook")
    require(r.get("audit_replicate") == audit_replicate(fingerprint, replicates), "the audit replicate is not the "
                                                                                    "fingerprint's")
    entries = r.get("per_replicate")
    require(isinstance(entries, list) and len(entries) == replicates and all(isinstance(e, Mapping) for e in entries),
            f"the refit bootstrap must list exactly {replicates} replicate entries")
    final = rulebook_from_dict(read_json(book))
    expected = summarize(final, [_raw(e) for e in entries], replicates)
    require(expected["status"] == "OK" or bool(expected["reason"]), "an NE refit bootstrap needs its reason")
    require({k: r.get(k) for k in STATS_KEYS} == expected,
            "the refit bootstrap statistics differ from their recomputation from the stored replicate rules")
    if audit:
        audit_refit_bootstrap(ctx, path, cell, replicates)


def audit_refit_bootstrap(ctx, path: Path, cell: str, replicates: int) -> None:
    """Refit the record's audit replicate (chosen by its fingerprint) and require its stored rules: evidence that the
    stored replicates came from the frozen procedure (a costly check; the freeze runs it last)."""

    from cxr_audit.eval.bootstrap import SEED

    r = read_json(path)
    inp = refit_inputs(ctx, cell)
    if [s[0] for s in inp.specs] != r.get("antecedents"):
        raise ContractError("the refit bootstrap's antecedents differ from the frozen ones")
    b = r.get("audit_replicate")
    if not (isinstance(b, int) and not isinstance(b, bool) and 0 <= b < replicates):
        raise ContractError(f"the audit replicate {b!r} is not one of the {replicates} replicates")
    draws, rows = patient_rows(inp, replicates, SEED)
    stored = [e for e in r.get("per_replicate") or () if isinstance(e, Mapping) and e.get("replicate") == b]
    if len(stored) != 1 or normalized(run_replicate(inp, draws, rows, b)) != _raw(stored[0]):
        raise ContractError(f"replicate {b}, refitted again, differs from its stored result")
