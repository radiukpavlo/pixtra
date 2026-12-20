"""C6 certification arithmetic on validation_select anchors (G3 design R5 6.1, 6.2; SPEC 11.8, 11.9, E19, E20, E27,
E29, E30, E34; PI FINALs 20261118-1110, -1227 items 3-4).

Pure functions over the frozen rulebook's first-match structure: ``masks`` holds, for each non-default rule in its
frozen order, the Boolean "fires" vector over the N anchors; the default rule is last and fires where no other rule
does. Tiers use src ``production_rules.assign_tier`` (E29) and ``is_certified_minority`` (E34), intervals src
``wilson_interval`` with ``Z_95``. Nothing here changes the rulebook, reads a label or names the other half; the
consequent compared is the frozen full-train d_model. Route intervals are a patient-cluster percentile bootstrap
(2,000 replicates, seed 20260906) over the anchors, conditional on the frozen model, rulebook and tiers.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

TIER_WORD = "CERTIFIED (preliminary; selection half)"
TIERS = ("CERTIFIED", "PROVISIONAL", "UNCERTIFIED")
ROUTES = ("certified", "provisional", "uncertified", "default")
N_BOOT = 2000
SEED = 20260906


class CertifyError(ValueError):
    """Inconsistent input or a failed reconciliation; the message holds no identifier."""


def first_fire_index(masks: np.ndarray, n: int) -> np.ndarray:
    """Index of the first firing rule per anchor; the default index (len(masks)) where none fires."""
    masks = np.asarray(masks, dtype=bool).reshape(-1, n)
    out = np.full(n, masks.shape[0], dtype=int)
    open_rows = np.ones(n, dtype=bool)
    for i in range(masks.shape[0]):
        hit = open_rows & masks[i]
        out[hit] = i
        open_rows &= ~hit
    return out


def _rate(num: int, den: int) -> float | None:
    return num / den if den else None


def route_stats(sel: np.ndarray, o: np.ndarray, d: np.ndarray, n_total: int) -> dict[str, Any]:
    """The 6.2 fields of one route (``sel`` its anchors) without intervals."""
    n = int(sel.sum())
    agree = int((o[sel] == d[sel]).sum())
    d1, d0 = sel & (d == 1), sel & (d == 0)
    n_d1, n_d0 = int(d1.sum()), int(d0.sum())
    agree_d1, agree_d0 = int((o[d1] == 1).sum()), int((o[d0] == 0).sum())
    if n == 0:
        bal, reason = None, "EMPTY_ROUTE"
    elif n_d1 == 0 or n_d0 == 0:
        bal, reason = None, "CLASS_ABSENT"
    else:
        bal, reason = (agree_d1 / n_d1 + agree_d0 / n_d0) / 2.0, None
    return {"n": n, "N": n_total, "agree": agree, "fidelity": _rate(agree, n), "coverage": _rate(n, n_total),
            "faithful_coverage": _rate(agree, n_total), "n_d1": n_d1, "agree_d1": agree_d1, "n_d0": n_d0,
            "agree_d0": agree_d0, "balanced_fidelity": bal,
            "ne_reason": "EMPTY_ROUTE" if n == 0 else reason}


def _percentile(values: list[float]) -> list[float] | None:
    finite = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    if finite.size == 0:
        return None
    lo, hi = np.percentile(finite, (2.5, 97.5))
    return [float(lo), float(hi)]


def certify_valsel(masks: np.ndarray, consequents: Sequence[int], d_model: np.ndarray, clusters: Sequence[str],
                   policy=None, n_boot: int = N_BOOT, seed: int = SEED) -> dict[str, Any]:
    """Tiers (6.1), totals, routes and denominators (6.2) and the conflict-encounter rate for one rulebook.

    ``consequents`` lists every rule's consequent, the default last (len(masks) + 1 values); ``d_model`` the frozen
    d_model per anchor (0/1); ``clusters`` the patient of each anchor (the bootstrap unit)."""
    from cxr_audit.semtra.production_rules import (
        DEFAULT_POLICY,
        assign_tier,
        is_certified_minority,
        wilson_interval,
    )

    pol = policy or DEFAULT_POLICY
    d = np.asarray(d_model)
    n = len(d)
    masks = np.asarray(masks, dtype=bool).reshape(-1, n) if n else np.zeros((len(consequents) - 1, 0), dtype=bool)
    cons = [int(c) for c in consequents]
    if n == 0 or len(cons) != masks.shape[0] + 1 or not set(np.unique(d)) <= {0, 1} or len(clusters) != n:
        raise CertifyError("inconsistent certification input")
    fired = first_fire_index(masks, n)
    o = np.asarray([cons[i] for i in fired])
    records = []
    for i, c in enumerate(cons):
        m_i = fired == i
        matched, correct = int(m_i.sum()), int((d[m_i] == c).sum())
        lb, ub = wilson_interval(correct, matched)
        rec = {"position": i + 1, "is_default": i == len(cons) - 1, "consequent": c,
               "matched": matched, "correct": correct, "precision": _rate(correct, matched),
               "wilson_lb": lb if matched else None, "wilson_ub": ub if matched else None,
               "share_decided": matched / n, "ne_reason": None if matched else "ZERO_SUPPORT"}
        rec["tier"] = assign_tier(matched, correct, pol)
        rec["certified_minority"] = is_certified_minority(c, {**rec, "wilson_lb": lb if matched else None}, pol)
        records.append(rec)
    if sum(r["matched"] for r in records) != n:
        raise CertifyError("matched counts do not reconcile with N")
    nondefault, default = records[:-1], records[-1]
    route_of = np.asarray(["default" if i == len(cons) - 1 else records[i]["tier"].lower() for i in fired])
    routes = {r: route_stats(route_of == r, o, d, n) for r in ROUTES}
    routes["overall"] = route_stats(np.ones(n, dtype=bool), o, d, n)
    if sum(routes[r]["n"] for r in ROUTES) != n:
        raise CertifyError("route counts do not reconcile with N")
    later_conflict = np.zeros(n, dtype=bool)
    for row in range(n):
        f = fired[row]
        if f < masks.shape[0]:
            later_conflict[row] = any(masks[j, row] and cons[j] != cons[f] for j in range(f + 1, masks.shape[0]))
    ce_count = int(later_conflict.sum())
    # patient-cluster percentile bootstrap, conditional on the frozen rulebook and tiers
    uniq, inv = np.unique(np.asarray(clusters, dtype=object).astype(str), return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(len(uniq))]
    rng = np.random.default_rng(seed)
    rate_keys = ("fidelity", "coverage", "faithful_coverage", "balanced_fidelity")
    boot: dict[str, dict[str, list]] = {r: {k: [] for k in rate_keys} for r in (*ROUTES, "overall")}
    boot_ce = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([members[k] for k in pick])
        nb = len(idx)
        for r in (*ROUTES, "overall"):
            sel = np.ones(nb, dtype=bool) if r == "overall" else route_of[idx] == r
            st = route_stats(sel, o[idx], d[idx], nb)
            for k in rate_keys:
                boot[r][k].append(st[k])
        boot_ce.append(later_conflict[idx].mean())
    for r in (*ROUTES, "overall"):
        for k in rate_keys:
            routes[r][f"{k}_ci95"] = _percentile(boot[r][k]) if routes[r][k] is not None else None
    tier_counts = {t: sum(r["tier"] == t for r in nondefault) for t in TIERS}
    by_class = {"positive": sum(r["tier"] == "CERTIFIED" and r["consequent"] == pol.positive_class for r in records),
                "negative": sum(r["tier"] == "CERTIFIED" and r["consequent"] == pol.negative_class for r in records)}
    not_estimable = [{"quantity": f"rule_{r['position']}_precision", "reason": "ZERO_SUPPORT"}
                     for r in records if r["matched"] == 0]
    not_estimable += [{"quantity": f"routes.{k}.balanced_fidelity", "reason": v["ne_reason"]}
                      for k, v in routes.items() if v["ne_reason"] is not None]
    return {"tier_word": TIER_WORD, "partition": "validation_select", "N": n, "n_rules": len(nondefault),
            "rules": nondefault, "default_rule": default, "tier_counts_nondefault": tier_counts,
            "certified_rules_by_class_all": by_class,
            "n_certified_minority_all": sum(bool(r["certified_minority"]) for r in records),
            "n_rules_zero_matched": sum(r["matched"] == 0 for r in records), "routes": routes,
            "conflict_encounter_count": ce_count, "conflict_encounter_rate": ce_count / n,
            "conflict_encounter_rate_ci95": _percentile(boot_ce),
            "bootstrap": {"replicates": n_boot, "seed": seed, "unit": "patient", "interval": "percentile"},
            "not_computed": ["semantic_support", "route_accuracy_against_label"], "not_estimable": not_estimable}


# ----------------------------------------------------------------------------------------------- s17 entry (C6)
# G3 design R5 6.1-6.3 and 10.1, on the validation_select anchors of one cell, from the frozen file and the C5
# inference arrays. The rulebook, decoders, cut points, baselines and tiers criteria are the frozen ones; the only
# consequent is the frozen full-train d_model. Nothing here reads a label or names the other half.
CERT_SCHEMA = "prelim01.rule_certification/1"
LABEL = "preliminary, single seed, development-stage"
CONSEQUENT = "d_model_full_train"
STAT_KEYS = ("matched", "correct", "precision", "wilson_lb", "wilson_ub")
CV_STAT_KEYS = ("recurrence", "matched", "precision", "wilson_lb", "wilson_ub")
VALSEL_KEYS = ("matched", "correct", "precision", "wilson_lb", "wilson_ub", "share_decided", "ne_reason")
SUMMARY_KEYS = ("n_rules", "tier_counts_nondefault", "certified_rules_by_class_all", "n_certified_minority_all",
                "n_rules_zero_matched", "routes", "conflict_encounter_rate", "conflict_encounter_count",
                "conflict_encounter_rate_ci95", "not_estimable")
# Design gaps (R5 10.1 names these per-rule keys; the frozen file holds no source for them): null, listed in the
# G3 code report. class_coverage_insertion is derived from the rulebook's class_coverage_replacement record.
UNSOURCED_RULE_KEYS = ("rule_id", "strict_on_discovery")


def decision_values(payload: dict[str, Any], A: np.ndarray, names: Sequence[str]):
    """The loaded payload's B-hat in original units (prelim_payload.predict) as a frame of the ``names`` columns."""
    import pandas as pd

    from .prelim_payload import predict

    B = predict(payload, A)
    col = {t: j for j, t in enumerate(payload["targets"].tolist())}
    if any(n not in col for n in names):
        raise CertifyError("a decoded attribute is not a payload target")
    return pd.DataFrame({n: B[:, col[n]] for n in names}, index=range(B.shape[0]))


def rule_masks(rulebook: dict[str, Any], frame) -> tuple[np.ndarray, list[int]]:
    """(the fires masks of the non-default rules in frozen order, every consequent with the default last)."""
    from cxr_audit.semtra.production_rules import Rule

    rules = [Rule.from_dict(r) for r in rulebook["rules"]]
    if not rules or not rules[-1].is_default or any(r.is_default for r in rules[:-1]):
        raise CertifyError("the frozen rulebook does not end with exactly one default rule")
    masks = np.asarray([r.mask(frame) for r in rules[:-1]], dtype=bool).reshape(len(rules) - 1, len(frame))
    return masks, [r.consequent for r in rules]


def routes_of(masks: np.ndarray, cert: dict[str, Any]) -> np.ndarray:
    """The route of every anchor (6.2): the deciding rule's tier, or "default" for r_0."""
    n = masks.shape[1]
    fired = first_fire_index(masks, n)
    tiers = [r["tier"].lower() for r in cert["rules"]]
    return np.asarray(["default" if i == len(tiers) else tiers[i] for i in fired])


def unstable_by_route(flags: Sequence[Sequence[str]], route: np.ndarray) -> dict[str, Any]:
    """Deviation 27 (structure not fixed by R5): per route and overall, the anchors, the anchors with at least one
    UNSTABLE_ESTIMATE feature (src ``instability_flags``) and the count per feature. Flags never change matching."""
    out = {}
    for r in (*ROUTES, "overall"):
        sel = np.ones(len(route), dtype=bool) if r == "overall" else route == r
        idx = np.flatnonzero(sel)
        by: dict[str, int] = {}
        for i in idx:
            for f in flags[i]:
                by[f] = by.get(f, 0) + 1
        out[r] = {"n": int(idx.size), "n_flagged": int(sum(bool(flags[i]) for i in idx)),
                  "by_feature": dict(sorted(by.items()))}
    return out


def _rule_record(i: int, rb: dict, cv: dict, v: dict, replacement: Any, positive: int) -> dict[str, Any]:
    disc = rb.get("discovery") or {}
    inserted = bool(replacement and not rb["is_default"] and rb["consequent"] == positive
                    and list(rb["names"]) == list(replacement.get("by") or []))
    return {"position": i + 1, **{k: None for k in UNSOURCED_RULE_KEYS}, "sentence": rb["sentence"],
            "formal": rb["formal"], "consequent": rb["consequent"], "ladder_level": rb["level"],
            "class_coverage_insertion": inserted, "discovery": {k: disc.get(k) for k in STAT_KEYS},
            "cross_validated": {k: cv.get(k) for k in CV_STAT_KEYS}, "valsel": {k: v[k] for k in VALSEL_KEYS},
            "tier": v["tier"], "certified_minority": v["certified_minority"]}


def baseline_certification(record: dict[str, Any], frame, d: np.ndarray, clusters: Sequence[str], policy,
                           n_boot: int = N_BOOT) -> dict[str, Any]:
    """A frozen baseline (CART, 1R, majority) on the same frame, tiered by E29 with the same totals and routes (its
    last leaf decides where no earlier leaf fires, as the rulebook's default; src ``decide`` must cover every row)."""
    from cxr_audit.semtra.baselines import Baseline, decide

    bl = Baseline.from_dict(record)
    if bl.status != "OK":
        return {"status": bl.status, "reason": bl.reason}
    try:
        decide(bl, frame)
    except ValueError:
        raise CertifyError("a frozen baseline leaves a row undecided") from None
    masks = np.asarray([leaf.mask(frame) for leaf in bl.leaves[:-1]], dtype=bool).reshape(len(bl.leaves) - 1, len(frame))
    cert = certify_valsel(masks, [leaf.consequent for leaf in bl.leaves], d, clusters, policy, n_boot=n_boot)
    return {"status": "OK", "reason": "", **{k: cert[k] for k in ("rules", "default_rule", *SUMMARY_KEYS)}}


def certify_cell(*, body: dict[str, Any], frozen_sha256: str, receipt: dict[str, Any], receipt_sha256: str,
                 code_commit: str, frame, d_model: np.ndarray, clusters: Sequence[str], flags: Sequence[Sequence[str]],
                 rules_cfg: dict[str, Any], ensemble: dict[str, Any] | None = None,
                 per_fold: list[dict[str, Any]] | None = None, n_boot: int = N_BOOT) -> dict[str, Any]:
    """The certification JSON of one cell (R5 10.1, schema ``prelim01.rule_certification/1``) on the decision
    ``frame`` of the N anchors (rows aligned with ``d_model``, ``clusters`` and ``flags``)."""
    from cxr_audit.semtra.production_rules import RulePolicy

    from .prelim_schema import validate_result

    policy = RulePolicy.from_config(rules_cfg)
    rb = body["rulebook"]
    masks, cons = rule_masks(rb, frame)
    cert = certify_valsel(masks, cons, d_model, clusters, policy, n_boot=n_boot)
    records = [*cert["rules"], cert["default_rule"]]
    cv_rules = body["cross_validated"]["rules"]
    repl = rb.get("class_coverage_replacement")
    rules = [_rule_record(i, rb["rules"][i], cv_rules[i], records[i], repl, policy.positive_class)
             for i in range(len(records))]
    out = {"schema": CERT_SCHEMA, "label": LABEL, "tier_word": TIER_WORD, "partition": "validation_select",
           "cell": body["cell"], "head": body["head"], "consequent": CONSEQUENT, "frozen_rules_sha256": frozen_sha256,
           "allocation_receipt_sha256": receipt_sha256, "code_commit": code_commit, "N": cert["N"],
           "n_select_studies": receipt["n_select_studies"], "n_select_patients": receipt["n_select_patients"],
           "n_select_images": receipt["n_select_images"], "n_qc_excluded": receipt["n_qc_excluded_select"],
           "n_rules": cert["n_rules"], "rules": rules[:-1], "default_rule": rules[-1],
           **{k: cert[k] for k in SUMMARY_KEYS if k not in ("n_rules", "not_estimable")},
           "unstable_estimate_by_route": unstable_by_route(flags, routes_of(masks, cert)),
           "baselines": {name: baseline_certification(body["baselines"][name], frame, d_model, clusters, policy,
                                                      n_boot) for name in ("cart", "one_r", "majority")},
           "not_computed": ["semantic_support", "route_accuracy_against_label"],
           "not_estimable": cert["not_estimable"]}
    if ensemble is not None:
        out["ensemble_sensitivity"] = ensemble
    if per_fold is not None:
        out["per_fold_diagnostic"] = per_fold
    validate_result(out)
    return out


def ensemble_sensitivity(rulebook: dict[str, Any], frame_ens, d_model: np.ndarray, clusters: Sequence[str], policy,
                         n_boot: int = N_BOOT) -> dict[str, Any]:
    """6.3: the frozen rulebook on the decision frame of the E26 B-space ensemble, consequent the frozen full-train
    d_model; tiers, E34 labels, totals and routes recomputed as in 6.1-6.2 (a sensitivity, never the primary)."""
    masks, cons = rule_masks(rulebook, frame_ens)
    cert = certify_valsel(masks, cons, d_model, clusters, policy, n_boot=n_boot)
    return {k: cert[k] for k in ("N", "rules", "default_rule", *SUMMARY_KEYS)}


def per_fold_diagnostic(rulebook: dict[str, Any], frames: Sequence, d_folds: Sequence[np.ndarray]) -> dict[str, Any]:
    """6.3, descriptive: for each fold model E_k the frozen rulebook on dec(T_k; A_k) against E_k's own d_model, its
    overall fidelity; the min-max is the only source of the fold-range slot (deviation 27: structure)."""
    folds = []
    for k, (frame, d) in enumerate(zip(frames, d_folds, strict=True)):
        masks, cons = rule_masks(rulebook, frame)
        o = np.asarray([cons[i] for i in first_fire_index(masks, len(frame))])
        agree = int((o == np.asarray(d)).sum())
        folds.append({"fold": k, "N": len(frame), "agree": agree, "fidelity": _rate(agree, len(frame))})
    fid = [f["fidelity"] for f in folds if f["fidelity"] is not None]
    return {"descriptive": True, "folds": folds, "fidelity_min": min(fid) if fid else None,
            "fidelity_max": max(fid) if fid else None}
