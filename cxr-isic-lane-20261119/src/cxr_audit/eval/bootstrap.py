"""Patient-cluster bootstrap (SPECIFICATION.md §13.1 "Evaluation units and uncertainty"; ``configs/bootstrap.yaml``):
fixed-model bootstrap, 2,000 replicates, seed 20260906, percentile 95 % intervals, paired draws for contrasts
(H2: rho(cnxt_grid) - rho(cnxt_gap) on the same patient resamples).

Draws are defined on the sorted list of the evaluation split's patient keys, so every cell, seed and estimand that
uses the same split and seed shares the same resampled patient lists. Replicate ``b`` draws ``n_patients`` patients
with replacement (NumPy PCG64 ``default_rng(seed)``); the draw is stored as a count per patient. Primary averages are
patient-weighted: the mean over patients of each patient's mean case-level loss. A statistic that is undefined in a
replicate is invalid there; with fewer than 95 % valid replicates the interval is ``NE`` (§13.1).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

REPLICATES = 2000
SEED = 20260906
CONFIDENCE = 0.95
MIN_VALID_FRACTION = 0.95


@dataclass(frozen=True)
class PatientDraws:
    """Shared patient-cluster bootstrap draws for one evaluation split."""

    patients: np.ndarray            # sorted unique patient keys
    counts: np.ndarray              # replicates x n_patients multiplicities
    seed: int

    @property
    def n_patients(self) -> int:
        return int(self.patients.size)

    @property
    def replicates(self) -> int:
        return int(self.counts.shape[0])

    def codes(self, groups: Sequence) -> np.ndarray:
        """Patient index of each row; every row's patient must belong to the split's patient list."""

        groups = np.asarray(groups)
        idx = np.searchsorted(self.patients, groups)
        idx = np.clip(idx, 0, self.n_patients - 1)
        if not (self.patients[idx] == groups).all():
            raise ValueError("a row's patient is not in the patient list of these draws")
        return idx


def make_draws(patients: Sequence, replicates: int = REPLICATES, seed: int = SEED) -> PatientDraws:
    keys = np.unique(np.asarray(patients))
    n = keys.size
    if n == 0:
        raise ValueError("no patients to resample")
    rng = np.random.default_rng(seed)
    counts = np.zeros((replicates, n), dtype=np.int32)
    for b in range(replicates):
        counts[b] = np.bincount(rng.integers(0, n, size=n), minlength=n)
    return PatientDraws(patients=keys, counts=counts, seed=seed)


def patient_means(values: np.ndarray, codes: np.ndarray, n_patients: int,
                  mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Per-patient mean of the observed case-level values and the indicator of patients with any observed value."""

    values = np.asarray(values, dtype=np.float64)
    ok = np.isfinite(values) if mask is None else (np.asarray(mask, dtype=bool) & np.isfinite(values))
    s = np.bincount(codes[ok], weights=values[ok], minlength=n_patients)
    k = np.bincount(codes[ok], minlength=n_patients).astype(np.float64)
    has = k > 0
    m = np.divide(s, k, out=np.full(n_patients, np.nan), where=has)
    return m, has


def weighted_patient_mean(pm: np.ndarray, has: np.ndarray, counts: np.ndarray | None = None) -> np.ndarray | float:
    """Patient-weighted mean; with ``counts`` (replicates x patients) one value per replicate (NaN if empty)."""

    x = np.where(has, pm, 0.0)
    w = has.astype(np.float64)
    if counts is None:
        return float(x.sum() / w.sum()) if w.sum() > 0 else float("nan")
    num = counts @ x
    den = counts @ w
    return np.divide(num, den, out=np.full(counts.shape[0], np.nan), where=den > 0)


@dataclass(frozen=True)
class Interval:
    estimate: float
    lower: float
    upper: float
    n_valid: int
    replicates: int
    status: str                     # "ok" or "NE"
    reason: str = ""

    def to_dict(self) -> dict:
        return {"estimate": self.estimate, "lower": self.lower, "upper": self.upper, "n_valid": self.n_valid,
                "replicates": self.replicates, "status": self.status, "reason": self.reason}


def percentile_interval(estimate: float, replicates: np.ndarray, confidence: float = CONFIDENCE,
                        min_valid_fraction: float = MIN_VALID_FRACTION) -> Interval:
    """Two-sided percentile interval (NumPy linear quantiles) over the valid replicates."""

    rep = np.asarray(replicates, dtype=np.float64)
    valid = rep[np.isfinite(rep)]
    a = (1.0 - confidence) / 2.0
    if not np.isfinite(estimate):
        return Interval(float("nan"), float("nan"), float("nan"), int(valid.size), int(rep.size), "NE",
                        "point_estimate_undefined")
    if valid.size < min_valid_fraction * rep.size:
        return Interval(float(estimate), float("nan"), float("nan"), int(valid.size), int(rep.size), "NE",
                        "fewer_than_95_percent_valid_replicates")
    lo, hi = np.quantile(valid, [a, 1.0 - a])
    return Interval(float(estimate), float(lo), float(hi), int(valid.size), int(rep.size), "ok")


def bootstrap_p_value(replicates: np.ndarray, null_value: float = 0.0,
                      min_valid_fraction: float = MIN_VALID_FRACTION) -> float:
    """Two-sided bootstrap p-value consistent with the percentile interval [PROPOSED; amendment of 2026-10-18].

    ``p = min(1, 2 * min(#{theta* <= theta0}, #{theta* >= theta0}) / B_valid)`` (SPEC §13.3). Pending the PI's A7
    decision; it is used only for the Benjamini-Hochberg families judged by the paired bootstrap. Under the interval's
    own rule (fewer than 95 % valid replicates is ``NE``) the p-value is NaN, so Benjamini-Hochberg never rejects it.
    """

    rep = np.asarray(replicates, dtype=np.float64)
    total = rep.size
    rep = rep[np.isfinite(rep)]
    if rep.size == 0 or rep.size < min_valid_fraction * total:
        return float("nan")
    lo = np.count_nonzero(rep <= null_value)
    hi = np.count_nonzero(rep >= null_value)
    return float(min(1.0, 2.0 * min(lo, hi) / rep.size))


def patient_cluster_bootstrap(statistic: Callable[[np.ndarray | None], np.ndarray | float],
                              draws: PatientDraws, confidence: float = CONFIDENCE) -> tuple[Interval, np.ndarray]:
    """Evaluate ``statistic(counts)`` on the full sample (``None``) and on every replicate's patient counts.

    ``statistic`` must accept ``None`` (point estimate, scalar) or a counts matrix (replicates x patients) and
    return one value per replicate. Paired contrasts call it with the same ``draws`` for both cells.
    """

    est = float(statistic(None))
    reps = np.asarray(statistic(draws.counts), dtype=np.float64)
    if reps.shape != (draws.replicates,):
        raise ValueError("the statistic must return one value per replicate")
    return percentile_interval(est, reps, confidence), reps
