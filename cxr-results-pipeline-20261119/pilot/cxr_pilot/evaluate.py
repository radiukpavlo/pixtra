"""Metrics with patient weighting and patient-cluster bootstrap intervals (SPECIFICATION.md 9.6, 13.1-13.3)."""
from __future__ import annotations

import numpy as np
from scipy import stats


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    y = np.asarray(y); s = np.asarray(s, dtype=np.float64)
    pos, neg = y == 1, y == 0
    n1, n0 = pos.sum(), neg.sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = stats.rankdata(s)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def average_precision(y: np.ndarray, s: np.ndarray) -> float:
    y = np.asarray(y)
    if y.sum() == 0:
        return np.nan
    o = np.argsort(-np.asarray(s, dtype=np.float64), kind="mergesort")
    ys = y[o]
    tp = np.cumsum(ys)
    prec = tp / np.arange(1, len(ys) + 1)
    return float((prec * ys).sum() / ys.sum())


def ece_equal_mass(y: np.ndarray, p: np.ndarray, bins: int = 10) -> tuple[float, list[int]]:
    o = np.argsort(p, kind="mergesort")
    parts = np.array_split(o, bins)
    e, n = 0.0, len(p)
    counts = []
    for idx in parts:
        if len(idx) == 0:
            counts.append(0); continue
        e += len(idx) / n * abs(p[idx].mean() - y[idx].mean())
        counts.append(int(len(idx)))
    return float(e), counts


def calibration_slope_intercept(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Logistic recalibration of logit(p) on the evaluation set (evaluation-only statistic)."""
    from scipy.optimize import minimize
    z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))

    def nll(t):
        eta = t[0] + t[1] * z
        return float(np.mean(np.logaddexp(0, eta) - y * eta))
    res = minimize(nll, np.array([0.0, 1.0]), method="BFGS")
    return float(res.x[0]), float(res.x[1])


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


def ci(reps: np.ndarray, alpha: float = 0.05) -> tuple[float, float, int]:
    r = reps[np.isfinite(reps)]
    if len(r) < 0.95 * len(reps):
        return np.nan, np.nan, int(len(r))                      # NE: too few valid replicates
    return float(np.quantile(r, alpha / 2)), float(np.quantile(r, 1 - alpha / 2)), int(len(r))


def boot_stat(bs: PatientBootstrap, rows: np.ndarray, fn, n_boot: int | None = None) -> np.ndarray:
    """Generic replicate evaluation of fn(row_indices) on patient resamples (slow path; for AUROC etc.)."""
    nb = n_boot or bs.n_boot
    out = np.full(nb, np.nan)
    for b in range(nb):
        idx = bs.rows_for(b, rows)
        if len(idx):
            try:
                out[b] = fn(idx)
            except Exception:
                out[b] = np.nan
    return out


def benjamini_hochberg(p: np.ndarray, q: float = 0.05) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    ok = np.isfinite(p)
    rej = np.zeros_like(p, dtype=bool)
    if ok.sum() == 0:
        return rej
    pv = p[ok]
    o = np.argsort(pv)
    m = len(pv)
    thr = q * (np.arange(1, m + 1) / m)
    passed = pv[o] <= thr
    k = np.flatnonzero(passed).max() + 1 if passed.any() else 0
    r = np.zeros(m, dtype=bool); r[o[:k]] = True
    rej[np.flatnonzero(ok)] = r
    return rej


def boot_pvalue(reps: np.ndarray) -> float:
    """Two-sided bootstrap p-value for a paired difference (share of replicates on the other side of zero)."""
    r = reps[np.isfinite(reps)]
    if len(r) == 0:
        return np.nan
    return float(min(1.0, 2 * min((r <= 0).mean(), (r >= 0).mean())))


def assemble_oof(cfg: dict, coh, key: str, sub: str = "transition"):
    """Held-out (cross-fitted) predictions: each row takes the prediction of the fold in which it was held out."""
    from pathlib import Path
    out = None
    for f in range(cfg["folds"]["n_outer"]):
        P = np.load(Path(cfg["paths"]["artifacts"]) / f"fold{f}" / sub / f"{key}.npy")
        if out is None:
            out = np.full_like(P, np.nan, dtype=np.float64)
        h = coh[f"role_f{f}"].to_numpy() == "heldout"
        out[h] = P[h]
    return out
