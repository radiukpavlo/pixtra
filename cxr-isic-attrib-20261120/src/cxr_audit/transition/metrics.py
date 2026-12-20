"""Per-feature reconstruction metrics and the S13 ``semantic-gate`` (SPECIFICATION.md §9.6 "Per-feature evaluation";
§11.2; §13.1; ADR-0004 decision 19: the gate runs on the cross-fitted out-of-fold train rows, not on
``validation_select``).

**Per-feature metrics (§9.6).** For each target on its observed rows: MAE, RMSE, median absolute error, signed bias,
training-SD-normalised MAE and RMSE, Pearson, Spearman, Lin's concordance; Bland-Altman bias and 95 % limits for the
primary geometry targets; Booleans also AUROC, average precision, raw-score Brier and, given calibrated probabilities,
calibration intercept and slope and a 10-equal-mass-bin ECE with realised bin counts; counts also level MAE. Loss
averages are patient-weighted (§13.1) and also published at study level; every metric carries a patient-cluster
bootstrap interval, and every ``NE`` goes to the failed-feature manifest.

**Reconstruction gate (§11.2, D37).** On the observed-target train anchor patients (one anchor study per patient by
the smallest ``SHA256("anchor-v3|" + patient_id + "|" + sample_id)``, chosen before any label is read), ``B̂^cf`` is
compared with the out-of-fold mean baseline (for fold k, the observed mean of ``E_k``'s training rows, train minus
fold k). A target passes when the patient-weighted relative MAE improvement is ≥ 5 % **and** its paired
patient-cluster bootstrap 95 % lower bound is > 0 (an ``NE`` interval fails), with ≥ 20 observed anchor patients
(discovery support); Booleans must also improve the raw-score Brier over the out-of-fold training prevalence. Only
train rows are read; the encoder-conditional ledger never decides eligibility.

Implementation readings (listed in the review request, to confirm):

* the out-of-fold baseline is the row mean of the observed values of train minus fold k (the population of the ridge
  intercept), and the Boolean Brier condition is a strict improvement of the point estimate (no interval);
* binary support counts distinct training patients with at least one explicit positive (negative) study;
* block-C reference availability counts applicable training anchor rows, one selected frontal image per study:
  ``NOT_APPLICABLE`` rows leave the denominator, every other unobserved state stays in it, and a zero denominator
  fails with a typed detail and no share (PI decision A7-SCI-20261022-K17, accepted by the integrator's review of
  547cee4/fb554fc, item 5; :func:`data_support_gates`);
* the ECE bin edges are the equal-mass quantiles of the evaluated sample and stay fixed in the replicates;
* the level MAE of a count compares the observed count with the prediction rounded half-up to the nearest level at
  or above zero (§9.5 forbids rounding only before WEDD);
* the calibration intercept is calibration-in-the-large (logistic with offset ``logit p``) and the slope is the
  coefficient of ``logit p`` in a two-parameter logistic fit; a fit that does not converge is undefined.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from cxr_audit.data.splits import anchor_rows
from cxr_audit.eval.bootstrap import (
    REPLICATES,
    SEED,
    Interval,
    PatientDraws,
    make_draws,
    patient_cluster_bootstrap,
    patient_means,
    percentile_interval,
    weighted_patient_mean,
)

MIN_IMPROVEMENT = 0.05
MIN_GATE_PATIENTS = 20
MIN_REFERENCE_PATIENTS = 50
MIN_BLOCK_C_ANCHOR_SHARE = 0.80
MIN_BINARY_SUPPORT = 20
MIN_DISTINCT_VALUES = 3
ECE_BINS = 10
ANCHOR_SALT = "anchor-v3|"


# --- anchors (§11.1) ------------------------------------------------------------------------------------------------

def anchor_key(patient_id: str, sample_id: str) -> str:
    return hashlib.sha256(f"{ANCHOR_SALT}{patient_id}|{sample_id}".encode()).hexdigest()




# --- weighted statistics (integer weights are bootstrap multiplicities) ---------------------------------------------

def _wmean(x: np.ndarray, w: np.ndarray) -> float:
    s = w.sum()
    return float((w * x).sum() / s) if s > 0 else float("nan")


def _wmedian(x: np.ndarray, w: np.ndarray) -> float:
    """Median of the replicated sample (mean of the two middle order statistics for an even total)."""

    keep = w > 0
    if not keep.any():
        return float("nan")
    order = np.argsort(x[keep], kind="stable")
    xs, cw = x[keep][order], np.cumsum(w[keep][order].astype(np.int64))
    total = int(cw[-1])
    lo = xs[np.searchsorted(cw, (total + 1) // 2, side="left")]
    hi = xs[np.searchsorted(cw, total // 2 + 1, side="left")]
    return float((lo + hi) / 2.0)


def _wmoments(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> tuple[float, float, float, float, float]:
    s = w.sum()
    if s <= 1:
        return (float("nan"),) * 5
    my, mp = (w * y).sum() / s, (w * p).sum() / s
    vy, vp = (w * (y - my) ** 2).sum() / s, (w * (p - mp) ** 2).sum() / s
    c = (w * (y - my) * (p - mp)).sum() / s
    return float(my), float(mp), float(vy), float(vp), float(c)


def _pearson(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> float:
    _, _, vy, vp, c = _wmoments(y, p, w)
    return c / np.sqrt(vy * vp) if vy > 0 and vp > 0 else float("nan")


def _wranks(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Mid-rank of each value in the replicated sample (ties share the average rank)."""

    vals, inv = np.unique(x, return_inverse=True)
    tot = np.bincount(inv, weights=w, minlength=vals.size)
    below = np.concatenate([[0.0], np.cumsum(tot)[:-1]])
    return (below + (tot + 1.0) / 2.0)[inv]


def _spearman(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> float:
    return _pearson(_wranks(y, w), _wranks(p, w), w)


def _lin_ccc(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> float:
    my, mp, vy, vp, c = _wmoments(y, p, w)
    den = vy + vp + (my - mp) ** 2
    return 2.0 * c / den if den > 0 else float("nan")


def _auroc(y: np.ndarray, s: np.ndarray, w: np.ndarray) -> float:
    pos, neg = y > 0.5, y <= 0.5
    wp, wn = (w * pos).sum(), (w * neg).sum()
    if wp <= 0 or wn <= 0:
        return float("nan")
    vals, inv = np.unique(s, return_inverse=True)
    pw = np.bincount(inv, weights=w * pos, minlength=vals.size)
    nw = np.bincount(inv, weights=w * neg, minlength=vals.size)
    neg_below = np.concatenate([[0.0], np.cumsum(nw)[:-1]])
    return float((pw * (neg_below + 0.5 * nw)).sum() / (wp * wn))


def _average_precision(y: np.ndarray, s: np.ndarray, w: np.ndarray) -> float:
    """Step-wise AP: precision at each distinct threshold weighted by the recall increment (as scikit-learn)."""

    pos = (y > 0.5).astype(np.float64)
    wp = (w * pos).sum()
    if wp <= 0 or (w * (1 - pos)).sum() <= 0:
        return float("nan")
    vals, inv = np.unique(-s, return_inverse=True)                 # descending score
    tp = np.cumsum(np.bincount(inv, weights=w * pos, minlength=vals.size))
    allw = np.cumsum(np.bincount(inv, weights=w, minlength=vals.size))
    precision = np.divide(tp, allw, out=np.zeros_like(tp), where=allw > 0)
    d_recall = np.diff(np.concatenate([[0.0], tp / wp]))
    return float((d_recall * precision).sum())


def _logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def _logistic(x: np.ndarray, y: np.ndarray, w: np.ndarray, offset: np.ndarray, with_slope: bool,
              iters: int = 100, tol: float = 1e-10) -> tuple[float, float]:
    """Weighted Newton fit of ``logit P(y=1) = a + b*x + offset`` (``b`` absent without a slope)."""

    X = np.column_stack([np.ones_like(x), x]) if with_slope else np.ones((x.size, 1))
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        mu = 1.0 / (1.0 + np.exp(-(X @ beta + offset)))
        g = X.T @ (w * (y - mu))
        H = (X * (w * mu * (1 - mu))[:, None]).T @ X
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            return float("nan"), float("nan")
        beta = beta + step
        if not np.isfinite(beta).all() or np.abs(beta).max() > 50:
            return float("nan"), float("nan")
        if np.abs(step).max() < tol:
            return float(beta[0]), (float(beta[1]) if with_slope else 0.0)
    return float("nan"), float("nan")


def _both_classes(y: np.ndarray, w: np.ndarray) -> bool:
    return (w * (y > 0.5)).sum() > 0 and (w * (y <= 0.5)).sum() > 0


def _calibration_intercept(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> float:
    if not _both_classes(y, w):
        return float("nan")
    lp = _logit(p)
    return _logistic(lp, y, w, offset=lp, with_slope=False)[0]


def _calibration_slope(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> float:
    if not _both_classes(y, w):
        return float("nan")
    lp = _logit(p)
    return _logistic(lp, y, w, offset=np.zeros_like(lp), with_slope=True)[1]


def ece_edges(p: np.ndarray, bins: int = ECE_BINS) -> np.ndarray:
    """Equal-mass bin edges (quantiles) of the evaluated probabilities."""

    edges = np.quantile(np.asarray(p, dtype=np.float64), np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    return edges


def _ece_bins(p: np.ndarray, edges: np.ndarray) -> np.ndarray:
    return np.clip(np.searchsorted(edges, p, side="right") - 1, 0, edges.size - 2)


def _ece(y: np.ndarray, p: np.ndarray, w: np.ndarray, edges: np.ndarray) -> float:
    b = _ece_bins(p, edges)
    nb = np.bincount(b, weights=w, minlength=edges.size - 1)
    if nb.sum() <= 0:
        return float("nan")
    yb = np.bincount(b, weights=w * y, minlength=edges.size - 1)
    pb = np.bincount(b, weights=w * p, minlength=edges.size - 1)
    gap = np.abs(np.divide(yb - pb, nb, out=np.zeros_like(nb), where=nb > 0))
    return float((nb * gap).sum() / nb.sum())


def _level(p: np.ndarray) -> np.ndarray:
    return np.floor(np.maximum(p, 0.0) + 0.5)


def _loa(e: np.ndarray, w: np.ndarray, sign: int) -> float:
    s = w.sum()
    if s <= 1:
        return float("nan")
    m = (w * e).sum() / s
    return float(m + sign * 1.96 * np.sqrt((w * (e - m) ** 2).sum() / (s - 1)))


# --- per-feature metrics (§9.6) -------------------------------------------------------------------------------------

@dataclass
class FeatureMetrics:
    target: str
    kind: str
    n_rows: int
    n_patients: int
    metrics: dict[str, Interval]
    extra: dict = field(default_factory=dict)

    @property
    def not_estimable(self) -> list[str]:
        return [k for k, v in self.metrics.items() if v.status != "ok"]

    def to_dict(self) -> dict:
        return {"target": self.target, "kind": self.kind, "n_rows": self.n_rows, "n_patients": self.n_patients,
                "metrics": {k: v.to_dict() for k, v in self.metrics.items()}, **self.extra}


def _ne(reason: str, replicates: int) -> Interval:
    return Interval(float("nan"), float("nan"), float("nan"), 0, replicates, "NE", reason)


def _scale(iv: Interval, sd: float) -> Interval:
    return Interval(iv.estimate / sd, iv.lower / sd, iv.upper / sd, iv.n_valid, iv.replicates, iv.status, iv.reason)


def _rows(fn: Callable[[np.ndarray], float], codes: np.ndarray, draws: PatientDraws) -> Interval:
    """Study-level statistic: rows carry their patient's multiplicity in each replicate."""

    est = fn(np.ones(codes.size))
    reps = np.array([fn(draws.counts[b, codes].astype(np.float64)) for b in range(draws.replicates)])
    return percentile_interval(est, reps)


def _patients(case_values: np.ndarray, codes: np.ndarray, draws: PatientDraws,
              transform: Callable[[Any], Any] | None = None) -> Interval:
    """Patient-weighted mean of a case-level loss (optionally transformed, e.g. the square root for RMSE)."""

    pm, has = patient_means(case_values, codes, draws.n_patients)

    def stat(counts):
        v = weighted_patient_mean(pm, has, counts)
        return v if transform is None else transform(np.asarray(v))

    return patient_cluster_bootstrap(stat, draws)[0]


def per_feature_metrics(B: np.ndarray, B_hat: np.ndarray, M: np.ndarray, *, targets: Sequence[str],
                        kinds: Sequence[str], patients: Sequence, train_sd: Sequence[float] | None = None,
                        probabilities: Mapping[str, np.ndarray] | None = None,
                        primary_geometry: Sequence[str] = (), draws: PatientDraws | None = None,
                        replicates: int = REPLICATES, seed: int = SEED) -> tuple[list[FeatureMetrics], list[dict]]:
    """§9.6 metrics on one evaluation split; returns the per-target records and the failed-feature manifest.

    ``B_hat`` holds the unprojected reconstructions (raw scores for Booleans); ``probabilities`` maps a Boolean target
    to its calibrated probabilities (§9.5). ``draws`` are the split's shared draws (§13.1); by default they are made
    from ``patients`` with the frozen seed.
    """

    B = np.asarray(B, dtype=np.float64)
    B_hat = np.asarray(B_hat, dtype=np.float64)
    M = np.asarray(M, dtype=bool)
    patients = np.asarray(patients)
    if not (B.shape == B_hat.shape == M.shape and B.shape[0] == patients.size and B.shape[1] == len(targets)):
        raise ValueError("B, B_hat, M, patients and targets must be aligned")
    draws = draws or make_draws(patients, replicates, seed)
    codes_all = draws.codes(patients)
    probabilities = probabilities or {}
    R = draws.replicates
    records, manifest = [], []
    for j, (name, kind) in enumerate(zip(targets, kinds, strict=True)):
        obs = M[:, j] & np.isfinite(B[:, j]) & np.isfinite(B_hat[:, j])
        y, p, codes = B[obs, j], B_hat[obs, j], codes_all[obs]
        out: dict[str, Interval] = {}
        extra: dict = {}
        if y.size == 0:
            out["mae"] = _ne("no_observed_rows", R)
        else:
            err, ae = p - y, np.abs(p - y)
            out["mae"] = _patients(ae, codes, draws)
            out["rmse"] = _patients(err ** 2, codes, draws, np.sqrt)
            out["bias"] = _patients(err, codes, draws)
            out["mae_study"] = _rows(lambda w, e=ae: _wmean(e, w), codes, draws)
            out["rmse_study"] = _rows(lambda w, e=err: float(np.sqrt(_wmean(e ** 2, w))), codes, draws)
            out["median_absolute_error"] = _rows(lambda w, e=ae: _wmedian(e, w), codes, draws)
            sd = None if train_sd is None else float(train_sd[j])
            if sd is not None and np.isfinite(sd) and sd > 0:
                out["mae_over_train_sd"] = _scale(out["mae"], sd)
                out["rmse_over_train_sd"] = _scale(out["rmse"], sd)
            else:
                out["mae_over_train_sd"] = out["rmse_over_train_sd"] = _ne("training_sd_not_positive", R)
            out["pearson"] = _rows(lambda w, a=y, b=p: _pearson(a, b, w), codes, draws)
            out["spearman"] = _rows(lambda w, a=y, b=p: _spearman(a, b, w), codes, draws)
            out["lin_ccc"] = _rows(lambda w, a=y, b=p: _lin_ccc(a, b, w), codes, draws)
            if name in primary_geometry:
                out["bland_altman_bias"] = _rows(lambda w, e=err: _wmean(e, w), codes, draws)
                out["bland_altman_lower"] = _rows(lambda w, e=err: _loa(e, w, -1), codes, draws)
                out["bland_altman_upper"] = _rows(lambda w, e=err: _loa(e, w, +1), codes, draws)
            if kind == "count":
                out["level_mae"] = _patients(np.abs(_level(p) - y), codes, draws)
            if kind == "bool":
                out["auroc"] = _rows(lambda w, a=y, b=p: _auroc(a, b, w), codes, draws)
                out["average_precision"] = _rows(lambda w, a=y, b=p: _average_precision(a, b, w), codes, draws)
                out["brier_raw"] = _patients(err ** 2, codes, draws)
                if name not in probabilities:
                    for k in ("calibration_intercept", "calibration_slope", "ece"):
                        out[k] = _ne("no_calibrated_probabilities", R)
                else:
                    q = np.asarray(probabilities[name], dtype=np.float64)[obs]
                    edges = ece_edges(q)
                    out["brier_calibrated"] = _patients((q - y) ** 2, codes, draws)
                    out["calibration_intercept"] = _rows(lambda w, a=y, b=q: _calibration_intercept(a, b, w),
                                                         codes, draws)
                    out["calibration_slope"] = _rows(lambda w, a=y, b=q: _calibration_slope(a, b, w), codes, draws)
                    out["ece"] = _rows(lambda w, a=y, b=q, e=edges: _ece(a, b, w, e), codes, draws)
                    extra["ece_bin_counts"] = np.bincount(_ece_bins(q, edges), minlength=ECE_BINS).tolist()
        rec = FeatureMetrics(name, kind, int(y.size), int(np.unique(codes).size), out, extra)
        records.append(rec)
        manifest.extend({"target": name, "metric": m, "reason": out[m].reason, "n_valid": out[m].n_valid}
                        for m in rec.not_estimable)
    return records, manifest


# --- data-support gates (§11.2; they read no reconstruction) --------------------------------------------------------

@dataclass
class SupportResult:
    target: str
    passed: bool
    reasons: list[str]
    counts: dict
    details: dict[str, str] = field(default_factory=dict)     # reason -> typed detail (no number is manufactured)


NO_APPLICABLE_ANCHORS = "no_applicable_anchor_rows"


def _applicability(applicable: Any, shape: tuple[int, ...]) -> np.ndarray:
    """The n x p applicability mask of the block-C availability gate (A7-SCI-20261022-K17), refused unless supplied
    as a Boolean array of the shape of ``B``."""

    if applicable is None:
        raise ValueError("block-C reference availability needs the n x p applicability mask (False exactly where the "
                         "state is NOT_APPLICABLE; A7-SCI-20261022-K17); none was supplied")
    mask = np.asarray(applicable)
    if mask.dtype != bool or mask.shape != shape:
        raise ValueError(f"the applicability mask must be a Boolean array of shape {shape}, not {mask.dtype} "
                         f"{mask.shape}")
    return mask


def data_support_gates(B: np.ndarray, M: np.ndarray, *, targets: Sequence[str], kinds: Sequence[str],
                       patients: Sequence, anchors: np.ndarray, block_c: Sequence[str] = (),
                       applicable: np.ndarray | None = None,
                       definition_valid: Mapping[str, bool] | None = None) -> list[SupportResult]:
    """Definition, reference-availability, binary-support and variability gates on the train split.

    Block-C reference availability (§11.2; PI decision A7-SCI-20261022-K17, accepted by the integrator's source review
    of 547cee4/fb554fc, item 5): the counting unit is the training anchor row (one selected frontal image per study)
    on which the feature is applicable. ``applicable`` (n x p, False exactly where the state is ``NOT_APPLICABLE``) is
    required whenever ``block_c`` names an evaluated target, and is refused if absent, not Boolean or misshaped. The
    share is the observed anchor rows over the applicable anchor rows, so ``QC_BLOCKED``, missing, uncertain and
    not-localizable rows stay in the denominator; only structural ``NOT_APPLICABLE`` rows leave it. With no applicable
    anchor row the share is ``None`` and the gate fails with ``REFERENCE_AVAILABILITY_BLOCK_C`` and the detail
    :data:`NO_APPLICABLE_ANCHORS`, never a manufactured value. Every target records ``applicable_anchor_rows`` and
    ``not_applicable_anchor_rows`` when ``applicable`` is supplied. The SPEC §11.2 clause "non-random missingness
    reported separately" (carried from 3.0.0) is not implemented here and remains open."""

    B = np.asarray(B, dtype=np.float64)
    M = np.asarray(M, dtype=bool)
    patients = np.asarray(patients)
    anchors = np.asarray(anchors, dtype=bool)
    if applicable is not None or any(t in block_c for t in targets):
        applicable = _applicability(applicable, B.shape)
    out = []
    for j, (name, kind) in enumerate(zip(targets, kinds, strict=True)):
        obs = M[:, j] & np.isfinite(B[:, j])
        reasons = []
        details: dict[str, str] = {}
        counts: dict = {"observed_patients": int(np.unique(patients[obs]).size),
                        "anchor_rows": int(anchors.sum()), "observed_anchor_rows": int((obs & anchors).sum())}
        if applicable is not None:
            counts["applicable_anchor_rows"] = int((anchors & applicable[:, j]).sum())
            counts["not_applicable_anchor_rows"] = int((anchors & ~applicable[:, j]).sum())
        if definition_valid is not None and not definition_valid.get(name, False):
            reasons.append("DEFINITION_OR_PROVENANCE")
        if counts["observed_patients"] < MIN_REFERENCE_PATIENTS:
            reasons.append("REFERENCE_AVAILABILITY")
        if name in block_c:
            if (obs & ~applicable[:, j]).any():      # direct-caller guard; unreachable from S13 (BTable.M is OBSERVED)
                raise ValueError(f"{name}: an observed reference on a NOT_APPLICABLE row")
            denominator = counts["applicable_anchor_rows"]
            share = counts["observed_anchor_rows"] / denominator if denominator else None
            counts["observed_anchor_share"] = share
            if share is None:
                reasons.append("REFERENCE_AVAILABILITY_BLOCK_C")
                details["REFERENCE_AVAILABILITY_BLOCK_C"] = NO_APPLICABLE_ANCHORS
            elif share < MIN_BLOCK_C_ANCHOR_SHARE:
                reasons.append("REFERENCE_AVAILABILITY_BLOCK_C")
        values = B[obs, j]
        if kind == "bool":
            counts["positive_patients"] = int(np.unique(patients[obs & (B[:, j] > 0.5)]).size)
            counts["negative_patients"] = int(np.unique(patients[obs & (B[:, j] <= 0.5)]).size)
            if min(counts["positive_patients"], counts["negative_patients"]) < MIN_BINARY_SUPPORT:
                reasons.append("BINARY_SUPPORT")
        else:
            counts["distinct_values"] = int(np.unique(values).size)
            counts["training_sd"] = float(values.std(ddof=1)) if values.size > 1 else 0.0
            if counts["distinct_values"] < MIN_DISTINCT_VALUES or not counts["training_sd"] > 0:
                reasons.append("VARIABILITY")
        out.append(SupportResult(name, not reasons, reasons, counts, details))
    return out


# --- reconstruction gate (§11.2, D37) -------------------------------------------------------------------------------

def oof_mean_baseline(B: np.ndarray, M: np.ndarray, folds: Sequence) -> np.ndarray:
    """For each row of fold k, the observed mean of each target over train minus fold k (``E_k``'s training rows)."""

    B = np.asarray(B, dtype=np.float64)
    M = np.asarray(M, dtype=bool) & np.isfinite(B)
    folds = np.asarray(folds)
    base = np.full(B.shape, np.nan)
    for k in np.unique(folds):
        rows = folds != k
        cnt = M[rows].sum(axis=0)
        s = np.where(M[rows], B[rows], 0.0).sum(axis=0)
        base[folds == k] = np.divide(s, cnt, out=np.full(B.shape[1], np.nan), where=cnt > 0)
    return base


@dataclass
class GateResult:
    target: str
    kind: str
    n_anchor_patients: int
    mae_cf: float
    mae_baseline: float
    improvement: Interval
    brier_cf: float | None
    brier_baseline: float | None
    passed: bool
    reasons: list[str]

    def to_dict(self) -> dict:
        return {"target": self.target, "kind": self.kind, "n_anchor_patients": self.n_anchor_patients,
                "mae_cf": self.mae_cf, "mae_baseline": self.mae_baseline, "improvement": self.improvement.to_dict(),
                "brier_cf": self.brier_cf, "brier_baseline": self.brier_baseline, "passed": self.passed,
                "reasons": self.reasons}


def reconstruction_gate(B: np.ndarray, bhat_cf: np.ndarray, M: np.ndarray, *, targets: Sequence[str],
                        kinds: Sequence[str], patients: Sequence, sample_ids: Sequence, folds: Sequence,
                        replicates: int = REPLICATES, seed: int = SEED, min_improvement: float = MIN_IMPROVEMENT,
                        min_patients: int = MIN_GATE_PATIENTS) -> list[GateResult]:
    """Reconstruction and discovery-support gates per target for one cell and seed (train rows only).

    ``bhat_cf`` is the S12 out-of-fold reconstruction (exactly one row per train study; raw scores for Booleans).
    Each target's draws are made on its observed anchor patients with the frozen seed and shared by both arms.
    """

    B = np.asarray(B, dtype=np.float64)
    bhat_cf = np.asarray(bhat_cf, dtype=np.float64)
    M = np.asarray(M, dtype=bool)
    patients = np.asarray(patients)
    folds = np.asarray(folds)
    if not (B.shape == bhat_cf.shape == M.shape and B.shape[0] == patients.size == folds.size):
        raise ValueError("B, bhat_cf, M, patients and folds must be aligned")
    anchors = anchor_rows(patients, sample_ids)
    base = oof_mean_baseline(B, M, folds)
    results = []
    for j, (name, kind) in enumerate(zip(targets, kinds, strict=True)):
        rows = anchors & M[:, j] & np.isfinite(B[:, j])
        n_pat = int(rows.sum())
        if n_pat < min_patients:
            results.append(GateResult(name, kind, n_pat, float("nan"), float("nan"),
                                      _ne("fewer_than_min_anchor_patients", replicates), None, None, False,
                                      ["DISCOVERY_SUPPORT"]))
            continue
        y, cf, mb = B[rows, j], bhat_cf[rows, j], base[rows, j]
        if not (np.isfinite(cf).all() and np.isfinite(mb).all()):
            raise ValueError(f"{name}: an observed anchor row lacks its out-of-fold reconstruction or baseline")
        draws = make_draws(patients[rows], replicates, seed)
        codes = draws.codes(patients[rows])
        ae_cf = np.bincount(codes, weights=np.abs(cf - y), minlength=draws.n_patients)
        ae_mb = np.bincount(codes, weights=np.abs(mb - y), minlength=draws.n_patients)

        def improvement(counts, a=ae_cf, b=ae_mb):
            if counts is None:
                return 1.0 - a.sum() / b.sum() if b.sum() > 0 else float("nan")
            num, den = counts @ a, counts @ b
            return 1.0 - np.divide(num, den, out=np.full(den.shape, np.nan), where=den > 0)

        iv, _ = patient_cluster_bootstrap(improvement, draws)
        reasons: list[str] = []
        if iv.status != "ok":
            reasons.append("RECONSTRUCTION_NE")
        else:
            if iv.estimate < min_improvement:
                reasons.append("RECONSTRUCTION_POINT_ESTIMATE")
            if not iv.lower > 0:
                reasons.append("RECONSTRUCTION_LOWER_BOUND")
        brier_cf = brier_mb = None
        if kind == "bool":
            brier_cf, brier_mb = float(np.mean((cf - y) ** 2)), float(np.mean((mb - y) ** 2))
            if not brier_cf < brier_mb:
                reasons.append("BRIER_NOT_IMPROVED")
        results.append(GateResult(name, kind, n_pat, float(np.mean(np.abs(cf - y))), float(np.mean(np.abs(mb - y))),
                                  iv, brier_cf, brier_mb, not reasons, reasons))
    return results


def rank_eligible(results: Sequence[GateResult], registry_order: Sequence[str],
                  eligible: Callable[[str], bool] | None = None) -> list[str]:
    """§11.2 ranking of passing targets: out-of-fold improvement (descending), ties by registry order."""

    pos = {t: i for i, t in enumerate(registry_order)}
    keep = [r for r in results if r.passed and (eligible is None or eligible(r.target))]
    missing = [r.target for r in keep if r.target not in pos]
    if missing:
        raise ValueError(f"targets missing from the registry order: {missing}")
    return [r.target for r in sorted(keep, key=lambda r: (-r.improvement.estimate, pos[r.target]))]


def semantic_gate(**options: Any) -> Any:
    """S13 stage entry: reads the S12 out-of-fold table and B, writes the gate ledger (:mod:`cxr_audit.stageio`).

    The computation is :func:`data_support_gates` plus :func:`reconstruction_gate`. ``--data-support-only`` runs only
    :func:`data_support_gates` for a unit of the full-train-only S12 path (PI FINAL 20261111-1951 item 2); it is chosen
    only explicitly, and the joint gate refuses such a unit.
    """

    from cxr_audit.stageio.fitting import (
        data_support_only_stage,
        gate_stage,
        refuse_full_train_only_products,
    )

    if options.pop("data_support_only", False):
        return data_support_only_stage(**options)
    refuse_full_train_only_products(options)
    return gate_stage(**options)
