"""S17 ``evaluate`` (SPECIFICATION.md §3.3 "Primary estimand, co-primary hypotheses, rulebook adequacy criteria and
tests"; §13; ADR-0004 decisions 8, 9 and 18).

**rho (§3.3).** For each eligible primary target ``j`` on the internal-test rows with an observed reference: the
patient-weighted MAE of the transition (``MAE_ridge,j``) and of the observed-training-mean baseline (``MAE_mean,j``),
each divided by the training SD; ``rho_j = 1 - MAE_ridge,j / MAE_mean,j``; ``rho_fam`` is the mean over the family's
estimable targets, and ``rho`` the mean over estimable families (union, centroid, bands), so the bands do not carry
three times the weight of the area. With fewer than two estimable families or two estimable targets the aggregate is
withdrawn (``NE``), never redefined. Intervals come from the paired patient-cluster bootstrap of §13.1 with one patient
draw shared by ridge, mean and every cell; a contrast uses only families estimable in every cell it involves.

**Tests.** H1 (95 % lower bound of ``rho(cnxt_grid)`` > 0.10) then H2 (lower bound of ``delta rho`` > 0) in fixed
sequence (:func:`cxr_audit.eval.multiplicity.fixed_sequence`); key secondary estimand 9 judges the same interval
against 0 and enters family F6 with the bootstrap p-value of §13.3 [PROPOSED; question to the PI]. The RMSE version of
rho is the secondary geometric estimand (no criterion).

**Rulebook adequacy (D36).** Criterion 1 (a CERTIFIED rule for each class, the default rule counting only if it is
CERTIFIED itself), criterion 1-minority [PENDING the A7 amendment; D55, E34: a positive-consequent rule not CERTIFIED
with ``m >= 15`` first-fire matches and Wilson lower bound ``>= 0.60`` counts for the positive class], criterion 2 (the
balanced fidelity E30 to ``d_model`` with patient-cluster lower bound ``>= 0.70``) and criterion 3 (certified coverage
with its interval, no threshold); reported met or not met, never repaired.

Implementation readings (to confirm): a target whose rho_j is undefined in a bootstrap replicate (no drawn patient
with an observed reference, or a zero baseline MAE) makes that replicate's aggregate invalid; an ``NE`` balanced
fidelity counts as criterion 2 not met.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from cxr_audit.eval.bootstrap import (
    Interval,
    PatientDraws,
    bootstrap_p_value,
    patient_means,
    percentile_interval,
    weighted_patient_mean,
)
from cxr_audit.eval.multiplicity import SequenceResult, fixed_sequence

PRIMARY_FAMILIES: dict[str, tuple[str, ...]] = {
    "union": ("box_union_fraction",),
    "centroid": ("box_centroid_x", "box_centroid_y"),
    "band": ("box_band_top_fraction", "box_band_middle_fraction", "box_band_bottom_fraction"),
}
H1_MARGIN = 0.10
H2_MARGIN = 0.0
ESTIMAND9_MARGIN = 0.0
MIN_FAMILIES = 2
MIN_TARGETS = 2
ADEQUACY_BF_LOWER = 0.70
MINORITY_MIN_MATCHED = 15
MINORITY_MIN_WILSON_LB = 0.60
POSITIVE_CLASS = 1


# --- rho ------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class TargetErrors:
    """Signed errors of the transition and of the training-mean baseline on one target's observed test rows."""

    target: str
    codes: np.ndarray                  # patient index (in the split's draws) of each observed row
    err_model: np.ndarray
    err_mean: np.ndarray
    train_sd: float


def target_errors(target: str, y: np.ndarray, yhat: np.ndarray, observed: np.ndarray, ybar_train: float,
                  train_sd: float, patients: Sequence, draws: PatientDraws) -> TargetErrors:
    y = np.asarray(y, dtype=np.float64)
    yhat = np.asarray(yhat, dtype=np.float64)
    obs = np.asarray(observed, dtype=bool) & np.isfinite(y)
    if not np.isfinite(yhat[obs]).all():
        raise ValueError(f"{target}: an observed test row has no reconstruction")
    codes = draws.codes(np.asarray(patients)[obs])
    return TargetErrors(target, codes, yhat[obs] - y[obs], ybar_train - y[obs], float(train_sd))


def _target_rho(te: TargetErrors, n_patients: int, counts: np.ndarray | None, loss: str):
    if te.codes.size == 0 or not te.train_sd > 0:
        return float("nan") if counts is None else np.full(counts.shape[0], np.nan)
    f = np.abs if loss == "mae" else np.square
    pm_m, has = patient_means(f(te.err_model), te.codes, n_patients)
    pm_b, _ = patient_means(f(te.err_mean), te.codes, n_patients)
    m = np.asarray(weighted_patient_mean(pm_m, has, counts), dtype=np.float64)
    b = np.asarray(weighted_patient_mean(pm_b, has, counts), dtype=np.float64)
    if loss == "rmse":
        m, b = np.sqrt(m), np.sqrt(b)
    m, b = m / te.train_sd, b / te.train_sd
    out = 1.0 - np.divide(m, b, out=np.full(np.shape(b), np.nan), where=b > 0)
    return float(out) if counts is None else out


@dataclass
class RhoResult:
    interval: Interval
    replicates: np.ndarray
    families: dict[str, tuple[str, ...]]          # the estimable families and targets used
    per_target: dict[str, float]
    per_family: dict[str, float]
    status: str = "ok"                            # "ok" or "NE" (aggregate withdrawn)
    reason: str = ""

    @property
    def lower(self) -> float:
        return self.interval.lower

    def to_dict(self) -> dict[str, Any]:
        return {"interval": self.interval.to_dict(), "families": {k: list(v) for k, v in self.families.items()},
                "per_target": self.per_target, "per_family": self.per_family, "status": self.status,
                "reason": self.reason}


def estimable_families(errors: Mapping[str, TargetErrors], draws: PatientDraws,
                       families: Mapping[str, Sequence[str]] = PRIMARY_FAMILIES,
                       loss: str = "mae") -> dict[str, tuple[str, ...]]:
    """Families with at least one target whose point ``rho_j`` is defined."""

    out = {}
    for fam, targets in families.items():
        ok = tuple(t for t in targets if t in errors and np.isfinite(_target_rho(errors[t], draws.n_patients, None,
                                                                                  loss)))
        if ok:
            out[fam] = ok
    return out


def _aggregate(errors: Mapping[str, TargetErrors], fams: Mapping[str, Sequence[str]], draws: PatientDraws,
               counts: np.ndarray | None, loss: str):
    fam_vals = []
    for targets in fams.values():
        vals = [_target_rho(errors[t], draws.n_patients, counts, loss) for t in targets]
        fam_vals.append(np.mean(np.vstack([np.atleast_1d(v) for v in vals]), axis=0))
    agg = np.mean(np.vstack(fam_vals), axis=0)
    return float(agg[0]) if counts is None else agg


def _withdrawn(draws: PatientDraws, fams: Mapping[str, Sequence[str]], reason: str) -> RhoResult:
    nan = float("nan")
    iv = Interval(nan, nan, nan, 0, draws.replicates, "NE", reason)
    return RhoResult(iv, np.full(draws.replicates, np.nan), dict(fams), {}, {}, "NE", reason)


def linear_contrast(errors_by_cell: Mapping[str, Mapping[str, TargetErrors]], weights: Mapping[str, float],
                    draws: PatientDraws, families: Mapping[str, Sequence[str]] = PRIMARY_FAMILIES,
                    loss: str = "mae") -> RhoResult:
    """``sum_c w_c rho_c`` with paired replicates; families restricted to those estimable in every involved cell.

    One cell with weight 1 gives rho itself; ``{grid: 1, gap: -1}`` gives delta rho (E21).
    """

    est = [estimable_families(errors_by_cell[c], draws, families, loss) for c in weights]
    common = {f: tuple(t for t in families[f] if all(t in e.get(f, ()) for e in est))
              for f in families if all(f in e for e in est)}
    common = {f: ts for f, ts in common.items() if ts}
    if len(common) < MIN_FAMILIES or sum(len(ts) for ts in common.values()) < MIN_TARGETS:
        return _withdrawn(draws, common, "fewer_than_two_estimable_families_or_targets")
    point = sum(w * _aggregate(errors_by_cell[c], common, draws, None, loss) for c, w in weights.items())
    reps = sum(w * _aggregate(errors_by_cell[c], common, draws, draws.counts, loss) for c, w in weights.items())
    per_target, per_family = {}, {}
    if len(weights) == 1:
        (cell,) = weights
        for f, ts in common.items():
            vals = [_target_rho(errors_by_cell[cell][t], draws.n_patients, None, loss) for t in ts]
            per_target.update(dict(zip(ts, vals, strict=True)))
            per_family[f] = float(np.mean(vals))
    interval = percentile_interval(point, reps)
    if interval.status != "ok":                   # too few valid replicates: no interval, no test, no p-value
        return RhoResult(interval, np.asarray(reps), common, per_target, per_family, "NE", interval.reason)
    return RhoResult(interval, np.asarray(reps), common, per_target, per_family)


def primary_rho(errors: Mapping[str, TargetErrors], draws: PatientDraws, loss: str = "mae") -> RhoResult:
    """rho of one cell and seed (``loss="rmse"`` gives the secondary geometric estimand)."""

    return linear_contrast({"cell": errors}, {"cell": 1.0}, draws, loss=loss)


@dataclass
class CoPrimary:
    rho_grid: RhoResult
    delta_rho: RhoResult
    sequence: SequenceResult
    estimand9: dict[str, Any] = field(default_factory=dict)


def co_primary(errors_grid: Mapping[str, TargetErrors], errors_gap: Mapping[str, TargetErrors],
               draws: PatientDraws) -> CoPrimary:
    """H1 and H2 in fixed sequence on one shared draw, and estimand 9 (its test is decided in F6)."""

    rho = primary_rho(errors_grid, draws)
    delta = linear_contrast({"cnxt_grid": errors_grid, "cnxt_gap": errors_gap}, {"cnxt_grid": 1.0, "cnxt_gap": -1.0},
                            draws)
    seq = fixed_sequence(rho.lower, delta.lower, H1_MARGIN, H2_MARGIN)
    testable = rho.status == "ok" and rho.interval.status == "ok"
    e9 = {"estimate": rho.interval.estimate, "lower": rho.lower, "upper": rho.interval.upper,
          "status": "ok" if testable else "NE", "reason": "" if testable else (rho.reason or rho.interval.reason),
          "interval_excludes_zero": bool(testable and np.isfinite(rho.lower) and rho.lower > ESTIMAND9_MARGIN),
          "p_value": bootstrap_p_value(rho.replicates, ESTIMAND9_MARGIN) if testable else float("nan"),
          "family": "F6", "p_value_status": "PROPOSED"}
    return CoPrimary(rho, delta, seq, e9)


# --- rulebook adequacy (D36; §3.3) ----------------------------------------------------------------------------------

def balanced_fidelity(o: np.ndarray, d: np.ndarray, w: np.ndarray | None = None) -> float:
    """E30: the mean of the rulebook's agreement with ``d_model`` within each class of ``d``."""

    o, d = np.asarray(o), np.asarray(d)
    w = np.ones(o.size) if w is None else np.asarray(w, dtype=np.float64)
    pos, neg = (w * (d == 1)).sum(), (w * (d == 0)).sum()
    if pos <= 0 or neg <= 0:
        return float("nan")
    return float(0.5 * ((w * ((o == 1) & (d == 1))).sum() / pos + (w * ((o == 0) & (d == 0))).sum() / neg))


def certified_minority(record: Mapping[str, Any], consequent: int, positive_class: int = POSITIVE_CLASS) -> bool:
    """E34 [PENDING A7]: a positive-consequent rule not CERTIFIED with ``m >= 15`` and Wilson lower bound ``>= 0.60``.

    The ``certified_minority`` field that :func:`cxr_audit.semtra.production_rules.certify` writes is used when the
    record has it; otherwise the label is computed from ``tier``, ``matched`` and ``wilson_lb``.
    """

    if "certified_minority" in record:
        return bool(record["certified_minority"])
    return bool(consequent == positive_class and record.get("tier") != "CERTIFIED"
                and record.get("matched", 0) >= MINORITY_MIN_MATCHED
                and (record.get("wilson_lb") or 0.0) >= MINORITY_MIN_WILSON_LB)


def _rows(fn, codes: np.ndarray, draws: PatientDraws) -> Interval:
    est = fn(np.ones(codes.size))
    reps = np.array([fn(draws.counts[b, codes].astype(np.float64)) for b in range(draws.replicates)])
    return percentile_interval(est, reps)


def rulebook_adequacy(*, tiers: Sequence[str], consequents: Sequence[int], records: Sequence[Mapping[str, Any]],
                      o: np.ndarray, d: np.ndarray, route_tier: Sequence[str], patients: Sequence,
                      draws: PatientDraws, classes: Sequence[int] = (0, 1)) -> dict[str, Any]:
    """The three D36 criteria and criterion 1-minority for one tier-labelled rulebook on internal test.

    ``tiers``, ``consequents`` and ``records`` (the certification records) are per rule, default included; ``o`` is the
    rulebook's decision, ``d`` the model decision and ``route_tier`` the tier of the rule that decided each test case.
    """

    tiers = list(tiers)
    consequents = [int(c) for c in consequents]
    minority = [certified_minority(r, c) for r, c in zip(records, consequents, strict=True)]
    certified = {c: any(t == "CERTIFIED" and k == c for t, k in zip(tiers, consequents, strict=True)) for c in classes}
    c1 = all(certified.values())
    c1m = all(certified[c] or (c == POSITIVE_CLASS and any(m and k == c for m, k in
                                                             zip(minority, consequents, strict=True)))
              for c in classes)
    codes = draws.codes(patients)
    o, d = np.asarray(o), np.asarray(d)
    bf = _rows(lambda w: balanced_fidelity(o, d, w), codes, draws)
    fid = _rows(lambda w: float((w * (o == d)).sum() / w.sum()), codes, draws)
    route = np.asarray(route_tier)
    cov = _rows(lambda w: float((w * (route == "CERTIFIED")).sum() / w.sum()), codes, draws)
    per_tier = {}
    for t in ("CERTIFIED", "PROVISIONAL", "UNCERTIFIED"):
        sel = route == t
        per_tier[t] = {"cases": int(sel.sum()),
                       "fidelity": float(np.mean(o[sel] == d[sel])) if sel.any() else float("nan"),
                       "balanced_fidelity": balanced_fidelity(o[sel], d[sel]) if sel.any() else float("nan")}
    return {
        "criterion_1": {"met": c1, "certified_by_class": {str(k): v for k, v in certified.items()}},
        "criterion_1_minority": {"met": c1m, "certified_minority_rules": [i for i, m in enumerate(minority) if m],
                                 "status": "PENDING_A7", "weaker_evidence": True},
        "criterion_2": {"met": bool(bf.status == "ok" and bf.lower >= ADEQUACY_BF_LOWER),
                        "balanced_fidelity": bf.to_dict(), "threshold": ADEQUACY_BF_LOWER},
        "criterion_3": {"certified_coverage": cov.to_dict(), "threshold": None},
        "fidelity": fid.to_dict(),
        "per_tier": per_tier,
    }


def evaluate(**options: Any) -> Any:
    """S17 ``evaluate`` stage entry (unblinding after ``FROZEN.json``; :mod:`cxr_audit.stageio`)."""

    from cxr_audit.stageio.evaluation import evaluate_stage

    return evaluate_stage(**options)
