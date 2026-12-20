"""Descriptive decision-conditioned presence reference of S17 (PI FINAL 1426, option A; implementation contract v1).

For each primary target ``j`` the reference prediction is the observed training mean of ``j`` among the training
rows whose frozen binary core decision (``Y_pcgr_core``) equals the evaluated row's own decision: training rows are
grouped by their out-of-fold decision (each ``E_k`` at its own frozen threshold), evaluated rows by the full-train
decision at its frozen threshold. Each group mean is the plain mean over the observed training values of ``j`` in that
group, the convention of rho's observed-training-mean baseline; training masks stay target-specific and a masked
value (a centroid of a negative row) is never imputed. Nothing here is fitted on evaluation rows, and no label stands
in for the model decision.

The descriptive relative reduction ``1 - MAE_ridge,j / MAE_presence,j`` uses rho's exact observed rows, patient
weighting, training SD and :class:`~cxr_audit.eval.bootstrap.PatientDraws`. The aggregate is the mean over the
accompanying rho's families of the family means over rho's targets (``RhoResult.families``), with intervals from the
same draws: no refitting of the group means in a replicate, no new seed, p-value, test or Benjamini-Hochberg family
(``eval.multiplicity.DESCRIPTIVE_ONLY``). The aggregate is ``NE`` when the accompanying rho is ``NE`` or any of its
targets has no defined reference point; it is never computed on another target or family set, and no evaluated row is
dropped or given the global mean instead.

Limitation (contract clause 7): outperforming this decision-conditioned reference measures incremental
reconstruction beyond that particular reference. It does not isolate position, prove causality or remove annotation
coupling, and a binary frozen decision is an imperfect proxy for presence. The earlier figure of about 93 percent is
training-pilot history only, not a result of this analysis.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from cxr_audit.eval.bootstrap import (
    Interval,
    PatientDraws,
    patient_means,
    percentile_interval,
    weighted_patient_mean,
)
from cxr_audit.eval.estimands import RhoResult, TargetErrors, _aggregate, _target_rho
from cxr_audit.eval.multiplicity import PRESENCE_REFERENCE

RHO = f"{PRESENCE_REFERENCE}.rho"
RHO_FAMILY = f"{PRESENCE_REFERENCE}.rho_family"
MAE_RIDGE = f"{PRESENCE_REFERENCE}.mae_ridge"
MAE_REFERENCE = f"{PRESENCE_REFERENCE}.mae_reference"
ESTIMANDS = (RHO, RHO_FAMILY, MAE_RIDGE, MAE_REFERENCE)
DECISIONS = (0, 1)
DEFINITIONS = {
    "reference": "observed training mean of target j among training rows whose frozen Y_pcgr_core decision equals the "
                 "evaluated row's decision (training rows: out-of-fold decision at the fold's frozen threshold; "
                 "evaluated rows: full-train decision at its frozen threshold)",
    MAE_RIDGE: "patient-weighted mean absolute error of the frozen full-train transition on rho's observed rows of "
               "target j, divided by rho's training SD of j",
    MAE_REFERENCE: "patient-weighted mean absolute error of the decision-conditioned reference on the same rows, "
                   "divided by the same training SD",
    RHO: "mean over rho's families of the family mean over rho's targets of 1 - MAE_ridge,j / MAE_reference,j",
}
LIMITATION = ("Outperforming this decision-conditioned reference measures incremental reconstruction beyond that "
              "reference; it does not isolate position, prove causality or remove annotation coupling, and a binary "
              "frozen decision is an imperfect proxy for presence. The earlier figure of about 93 percent is "
              "training-pilot history only.")


class PresenceRefusal(ValueError):
    """An input of the presence reference is misaligned or malformed; nothing is computed from it."""


def require_unique(ids: Sequence[str], what: str) -> None:
    if len(set(ids)) != len(ids):
        raise PresenceRefusal(f"{what}: a sample_id is repeated")


def index_of(ids: Sequence[str], source_ids: Sequence[str], what: str) -> np.ndarray:
    """Positions of ``ids`` in ``source_ids``; both must be unique and every id present (extra source rows are the
    caller's to count)."""

    require_unique(ids, what)
    require_unique(source_ids, f"{what} (source)")
    pos = {s: i for i, s in enumerate(source_ids)}
    missing = [s for s in ids if s not in pos]
    if missing:
        raise PresenceRefusal(f"{what}: {len(missing)} sample_id(s) missing from the source")
    return np.array([pos[s] for s in ids], dtype=np.int64)


def require_decisions(d: np.ndarray, n: int, what: str) -> np.ndarray:
    d = np.asarray(d)
    if d.shape != (n,) or not np.isin(d, DECISIONS).all():
        raise PresenceRefusal(f"{what}: needs one binary decision (0 or 1) per row")
    return d.astype(int)


@dataclass(frozen=True)
class GroupMeans:
    """The observed training means of one target by frozen decision group, with the group sizes."""

    target: str
    means: dict[int, float]
    counts: dict[int, int]
    status: str = "OK"
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"means": {str(g): (v if np.isfinite(v) else None) for g, v in self.means.items()},
                "counts": {str(g): c for g, c in self.counts.items()}, "status": self.status, "reason": self.reason}


def group_means(values: np.ndarray, observed: np.ndarray, decisions: np.ndarray,
                targets: Sequence[str]) -> dict[str, GroupMeans]:
    """Per target, the mean of the observed finite training values in each decision group; a group with no observed
    value makes the target ``NE`` (``missing_train_decision_group_<g>``), never a fallback to the global mean."""

    values = np.asarray(values, dtype=np.float64)
    observed = np.asarray(observed, dtype=bool)
    d = require_decisions(decisions, values.shape[0], "training decisions")
    out = {}
    for j, t in enumerate(targets):
        obs = observed[:, j] & np.isfinite(values[:, j])
        means, counts = {}, {}
        for g in DECISIONS:
            sel = obs & (d == g)
            counts[g] = int(sel.sum())
            means[g] = float(values[sel, j].mean()) if counts[g] else float("nan")
        empty = [g for g in DECISIONS if not counts[g]]
        out[t] = GroupMeans(t, means, counts, *(("NE", f"missing_train_decision_group_{empty[0]}") if empty else
                                                ("OK", "")))
    return out


def reference_errors(errors: Mapping[str, TargetErrors], y: np.ndarray, observed: np.ndarray, decisions: np.ndarray,
                     means: Mapping[str, GroupMeans], patients: Sequence, draws: PatientDraws,
                     targets: Sequence[str]) -> tuple[dict[str, TargetErrors], dict[str, str]]:
    """The reference's signed errors on exactly rho's observed rows of each target (``errors``, built by
    ``estimands.target_errors`` from the same ``y``, ``observed`` and patients), sharing rho's ``err_model`` and
    training SD; a target whose reference is undefined is left out with its reason."""

    y = np.asarray(y, dtype=np.float64)
    d = require_decisions(decisions, y.shape[0], "evaluated-row decisions")
    out, reasons = {}, {}
    for j, t in enumerate(targets):
        if t not in errors:
            continue
        te = errors[t]
        obs = np.asarray(observed[:, j], dtype=bool) & np.isfinite(y[:, j])
        codes = draws.codes(np.asarray(patients)[obs])
        if codes.shape != te.codes.shape or not np.array_equal(codes, te.codes):
            raise PresenceRefusal(f"{t}: the evaluated rows are not rho's observed rows")
        gm = means[t]
        if gm.status != "OK":
            reasons[t] = gm.reason
            continue
        ref = np.where(d[obs] == 1, gm.means[1], gm.means[0])
        if not np.isfinite(ref).all():
            reasons[t] = "nonfinite_reference_prediction"
            continue
        out[t] = TargetErrors(t, te.codes, te.err_model, ref - y[obs, j], te.train_sd)
    return out, reasons


def _scaled_mae(err: np.ndarray, te: TargetErrors, draws: PatientDraws) -> Interval:
    if te.codes.size == 0 or not te.train_sd > 0:
        return percentile_interval(float("nan"), np.full(draws.replicates, np.nan))
    pm, has = patient_means(np.abs(err), te.codes, draws.n_patients)
    point = weighted_patient_mean(pm, has, None) / te.train_sd
    return percentile_interval(point, np.asarray(weighted_patient_mean(pm, has, draws.counts)) / te.train_sd)


def _undefined(te: TargetErrors, n_patients: int) -> str:
    if te.codes.size == 0:
        return "no_observed_rows"
    if not te.train_sd > 0:
        return "zero_training_sd"
    pm, has = patient_means(np.abs(te.err_mean), te.codes, n_patients)
    return "zero_reference_loss" if not weighted_patient_mean(pm, has, None) > 0 else "point_estimate_undefined"


@dataclass
class PresenceResult:
    interval: Interval
    families: dict[str, tuple[str, ...]]               # rho's families and targets, the only set used
    per_family: dict[str, Interval]
    per_target: dict[str, float | None]                # point reduction; None where undefined
    mae_ridge: dict[str, Interval]
    mae_reference: dict[str, Interval]
    target_reasons: dict[str, str]
    status: str = "ok"
    reason: str = ""
    definitions: dict[str, str] = field(default_factory=lambda: dict(DEFINITIONS))

    def to_dict(self) -> dict[str, Any]:
        return {"interval": self.interval.to_dict(), "families": {k: list(v) for k, v in self.families.items()},
                "per_family": {f: iv.to_dict() for f, iv in self.per_family.items()}, "per_target": self.per_target,
                "target_reasons": self.target_reasons, "status": self.status, "reason": self.reason,
                "definitions": self.definitions, "limitation": LIMITATION}


def ne_interval(draws: PatientDraws, reason: str) -> Interval:
    nan = float("nan")
    return Interval(nan, nan, nan, 0, draws.replicates, "NE", reason)


def presence_reference(errors: Mapping[str, TargetErrors], ref_errors: Mapping[str, TargetErrors],
                       ref_reasons: Mapping[str, str], rho: RhoResult, draws: PatientDraws) -> PresenceResult:
    """The descriptive reduction against the reference on the accompanying ``rho``'s families and targets."""

    fams = {f: tuple(ts) for f, ts in rho.families.items()}
    reasons = dict(ref_reasons)
    per_target: dict[str, float | None] = {}
    mae_ridge, mae_ref = {}, {}
    for ts in fams.values():
        for t in ts:
            te = ref_errors.get(t)
            mae_ridge[t] = _scaled_mae(errors[t].err_model, errors[t], draws)
            if te is None:
                reasons.setdefault(t, "reference_unavailable")
                mae_ref[t] = ne_interval(draws, reasons[t])
                per_target[t] = None
                continue
            mae_ref[t] = _scaled_mae(te.err_mean, te, draws)
            point = _target_rho(te, draws.n_patients, None, "mae")
            per_target[t] = point if np.isfinite(point) else None
            if not np.isfinite(point):
                reasons[t] = _undefined(te, draws.n_patients)
    per_family = {}
    for f, ts in fams.items():
        bad = [t for t in ts if per_target.get(t) is None]
        if bad:
            per_family[f] = ne_interval(draws, f"undefined_reference_target:{','.join(bad)}")
            continue
        per_family[f] = percentile_interval(_aggregate(ref_errors, {f: ts}, draws, None, "mae"),
                                            _aggregate(ref_errors, {f: ts}, draws, draws.counts, "mae"))
    undefined = sorted(t for t in per_target if per_target[t] is None)
    if rho.status != "ok":
        reason = f"accompanying_rho_NE:{rho.reason}"
    elif undefined:
        reason = f"accompanying_rho_target_set_unusable:{','.join(undefined)}"
    else:
        reason = ""
    if reason:
        iv = ne_interval(draws, reason)
    else:
        iv = percentile_interval(_aggregate(ref_errors, fams, draws, None, "mae"),
                                 _aggregate(ref_errors, fams, draws, draws.counts, "mae"))
    status = "ok" if iv.status == "ok" else "NE"
    return PresenceResult(iv, fams, per_family, per_target, mae_ridge, mae_ref, reasons, status,
                          iv.reason if status == "NE" else "")
