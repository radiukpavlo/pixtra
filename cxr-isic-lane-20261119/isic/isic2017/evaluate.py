"""Metrics and cluster-bootstrap intervals for the ISIC 2017 exploratory study.

Verbatim ports from pilot/cxr_pilot/evaluate.py at commit 6a0dbecf (auroc, average_precision, ece_equal_mass,
calibration_slope_intercept, PatientBootstrap, ci, boot_stat; assemble_oof, benjamini_hochberg and boot_pvalue are
not ported). Function bodies and numeric defaults are unchanged; SPECIFICATION.md references in the ported
docstrings point to the pilot specification. ``GroupBootstrap`` is an alias of ``PatientBootstrap``: in ISIC the
resampled clusters are detected-duplicate groups, not patients.

Exploratory, not pre-registered.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


# Ported from pilot/cxr_pilot/evaluate.py auroc (6a0dbecf)
def auroc(y: np.ndarray, s: np.ndarray) -> float:
    y = np.asarray(y); s = np.asarray(s, dtype=np.float64)
    pos, neg = y == 1, y == 0
    n1, n0 = pos.sum(), neg.sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = stats.rankdata(s)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


# Ported from pilot/cxr_pilot/evaluate.py average_precision (6a0dbecf)
def average_precision(y: np.ndarray, s: np.ndarray) -> float:
    y = np.asarray(y)
    if y.sum() == 0:
        return np.nan
    o = np.argsort(-np.asarray(s, dtype=np.float64), kind="mergesort")
    ys = y[o]
    tp = np.cumsum(ys)
    prec = tp / np.arange(1, len(ys) + 1)
    return float((prec * ys).sum() / ys.sum())


# Ported from pilot/cxr_pilot/evaluate.py ece_equal_mass (6a0dbecf)
def ece_equal_mass(y: np.ndarray, p: np.ndarray, bins: int = 10) -> tuple[float, list[int]]:
    o = np.argsort(p, kind="mergesort")
    parts = np.array_split(o, bins)
    e, n = 0.0, len(p)
    counts = []
    for idx in parts:
        if len(idx) == 0:
            counts.append(0); continue
        e += len(idx) / n * abs(p[idx].mean() - y[idx].mean())
        counts.append(int(len(idx)))  # noqa: RUF046
    return float(e), counts


# Ported from pilot/cxr_pilot/evaluate.py calibration_slope_intercept (6a0dbecf)
def calibration_slope_intercept(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Logistic recalibration of logit(p) on the evaluation set (evaluation-only statistic)."""
    from scipy.optimize import minimize
    z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))

    def nll(t):
        eta = t[0] + t[1] * z
        return float(np.mean(np.logaddexp(0, eta) - y * eta))
    res = minimize(nll, np.array([0.0, 1.0]), method="BFGS")
    return float(res.x[0]), float(res.x[1])


# Ported from pilot/cxr_pilot/evaluate.py PatientBootstrap (6a0dbecf)
class PatientBootstrap:
    """Shared patient resamples so paired comparisons use identical draws (SPECIFICATION.md 13.1)."""

    def __init__(self, groups: np.ndarray, n_boot: int, seed: int):
        self.groups = np.asarray(groups)
        self.ug, self.inv = np.unique(self.groups, return_inverse=True)
        rng = np.random.default_rng(seed)
        G = len(self.ug)
        draws = rng.integers(0, G, size=(n_boot, G))
        self.counts = np.zeros((n_boot, G), dtype=np.int32)
        for b in range(n_boot):
            self.counts[b] = np.bincount(draws[b], minlength=G)
        self.n_boot = n_boot

    def patient_means(self, values: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Within-patient mean of `values` over `rows` (bool mask over all rows); returns (patient idx, means)."""
        g = self.inv[rows]
        sums = np.bincount(g, weights=values[rows], minlength=len(self.ug))
        cnt = np.bincount(g, minlength=len(self.ug))
        have = np.flatnonzero(cnt > 0)
        return have, sums[have] / cnt[have]

    def pw_mean(self, values: np.ndarray, rows: np.ndarray) -> tuple[float, np.ndarray]:
        """Patient-weighted mean and its bootstrap replicates (NaN replicate when no observed patient drawn)."""
        have, pm = self.patient_means(values, rows)
        point = float(pm.mean()) if len(pm) else np.nan
        c = self.counts[:, have].astype(np.float64)
        den = c.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            reps = (c @ pm) / den
        reps[den == 0] = np.nan
        return point, reps

    def rows_for(self, b: int, rows: np.ndarray) -> np.ndarray:
        """Row indices (with repetition) of replicate b restricted to `rows`."""
        idx = np.flatnonzero(rows)
        w = self.counts[b, self.inv[idx]]
        return np.repeat(idx, w)


# Ported from pilot/cxr_pilot/evaluate.py ci (6a0dbecf)
def ci(reps: np.ndarray, alpha: float = 0.05) -> tuple[float, float, int]:
    r = reps[np.isfinite(reps)]
    if len(r) < 0.95 * len(reps):
        return np.nan, np.nan, int(len(r))                      # NE: too few valid replicates  # noqa: RUF046
    return float(np.quantile(r, alpha / 2)), float(np.quantile(r, 1 - alpha / 2)), int(len(r))  # noqa: RUF046


# Ported from pilot/cxr_pilot/evaluate.py boot_stat (6a0dbecf)
def boot_stat(bs: PatientBootstrap, rows: np.ndarray, fn, n_boot: int | None = None) -> np.ndarray:
    """Generic replicate evaluation of fn(row_indices) on patient resamples (slow path; for AUROC etc.)."""
    nb = n_boot or bs.n_boot
    out = np.full(nb, np.nan)
    for b in range(nb):
        idx = bs.rows_for(b, rows)
        if len(idx):
            try:
                out[b] = fn(idx)
            except Exception:  # noqa: BLE001
                out[b] = np.nan
    return out


# In ISIC the bootstrap clusters are detected-duplicate groups, not patients; the class is the pilot class unchanged.
GroupBootstrap = PatientBootstrap
