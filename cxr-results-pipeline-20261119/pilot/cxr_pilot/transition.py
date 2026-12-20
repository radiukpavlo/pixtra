"""Leakage-controlled transition from matrix A to the typed semantic matrix B (SPECIFICATION.md 9.1-9.4).

All decompositions run in Float64 on the CPU (execution rule R7). Row convention: A (n x k), B (n x l),
T (k x l); predictions B_hat = Z W + 1 c^T with an unpenalised intercept per target (E4-E6).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

EPS = np.finfo(np.float64).eps


# --------------------------------------------------------------------------- latent preprocessing (E2)

@dataclass
class LatentPrep:
    keep: np.ndarray
    mu: np.ndarray
    sd: np.ndarray
    V: np.ndarray
    explained: float
    rank: int

    def transform(self, A: np.ndarray) -> np.ndarray:
        return ((A[:, self.keep] - self.mu) / self.sd) @ self.V


def fit_latent(A: np.ndarray, var_frac: float = 0.99, cap: int = 128) -> LatentPrep:
    A = np.asarray(A, dtype=np.float64)
    sd_all = A.std(axis=0, ddof=1)
    keep = np.flatnonzero(sd_all > 0)
    mu = A[:, keep].mean(axis=0)
    sd = sd_all[keep]
    X = (A[:, keep] - mu) / sd
    _, s, Vt = np.linalg.svd(X, full_matrices=False)
    ev = s ** 2
    cum = np.cumsum(ev) / ev.sum()
    r = int(np.searchsorted(cum, var_frac) + 1)
    r = min(r, cap, X.shape[0] - 1)
    return LatentPrep(keep, mu, sd, Vt[:r].T, float(cum[r - 1]), r)


# --------------------------------------------------------------------------- target transforms (E3)

@dataclass
class TargetPrep:
    mu: np.ndarray
    s: np.ndarray

    def fwd(self, B: np.ndarray) -> np.ndarray:
        return (B - self.mu) / self.s

    def inv(self, Y: np.ndarray) -> np.ndarray:
        return Y * self.s + self.mu


def fit_targets(B: np.ndarray, M: np.ndarray, is_bool: np.ndarray) -> TargetPrep:
    """Booleans: mu = 0, s = 1; fractions and counts: observed-training mean and SD (constant -> s = 1)."""
    l = B.shape[1]
    mu, s = np.zeros(l), np.ones(l)
    for j in range(l):
        if is_bool[j]:
            continue
        v = B[M[:, j], j]
        if v.size:
            mu[j] = v.mean()
            sj = v.std(ddof=1) if v.size > 1 else 0.0
            s[j] = sj if sj > 0 else 1.0
    return TargetPrep(mu, s)


# --------------------------------------------------------------------------- masked ridge (E4-E5)

def ridge_path(Z: np.ndarray, y: np.ndarray, lambdas) -> list[tuple[np.ndarray, float]]:
    """Mean-loss ridge with an unpenalised intercept for every lambda, sharing one thin SVD."""
    zbar, ybar = Z.mean(axis=0), y.mean()
    Zc, yc = Z - zbar, y - ybar
    U, s, Vt = np.linalg.svd(Zc, full_matrices=False)
    n = Z.shape[0]
    tol = max(n, Z.shape[1]) * EPS * (s[0] if s.size else 0.0)
    s_eff = np.where(s > tol, s, 0.0)
    Uty = U.T @ yc
    out = []
    for lam in lambdas:
        den = s_eff ** 2 + n * lam
        f = np.divide(s_eff, den, out=np.zeros_like(s_eff), where=den > 0)
        w = Vt.T @ (f * Uty)
        out.append((w, float(ybar - zbar @ w)))
    return out


def pinv_fit(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    """Historical P1/P2 estimator on centred columns: w = X_c^+ y_c with the SVD cutoff max(n,p)*eps*s_max."""
    xbar, ybar = X.mean(axis=0), y.mean()
    U, s, Vt = np.linalg.svd(X - xbar, full_matrices=False)
    tol = max(X.shape) * EPS * s[0]
    inv = np.where(s > tol, 1.0 / np.where(s > tol, s, 1.0), 0.0)
    w = Vt.T @ (inv * (U.T @ (y - ybar)))
    return w, float(ybar - xbar @ w)


def inner_folds(groups: np.ndarray, k: int, salt: str) -> np.ndarray:
    """Deterministic patient-grouped inner fold labels (hash order of unique groups, round-robin)."""
    import hashlib
    ug = np.unique(groups)
    order = sorted(ug, key=lambda g: hashlib.sha256((salt + str(g)).encode()).hexdigest())
    lab = {g: i % k for i, g in enumerate(order)}
    return np.asarray([lab[g] for g in groups])


@dataclass
class RidgeFit:
    prep: LatentPrep
    tprep: TargetPrep
    W: np.ndarray                  # r x l (NaN columns for targets excluded from fitting)
    c: np.ndarray                  # l
    lam: np.ndarray                # l (selected per target)
    fitted: np.ndarray             # bool l
    inner_scores: np.ndarray       # n_lambda x l mean inner-validation score
    oof: np.ndarray                # n_fit x l inner out-of-fold predictions at the selected lambda (original units)
    inner_oof_all: np.ndarray      # n_inner x n_all x l predictions of each inner-fold mapper for ALL rows
    fold_mae: np.ndarray           # n_inner x l inner-validation MAE at the selected lambda (original units)
    fold_mae_mean: np.ndarray      # n_inner x l inner-validation MAE of the inner-train mean baseline
    extra: dict = field(default_factory=dict)

    def predict(self, A: np.ndarray) -> np.ndarray:
        Z = self.prep.transform(A)
        Yh = Z @ np.nan_to_num(self.W) + self.c
        out = self.tprep.inv(Yh)
        out[:, ~self.fitted] = np.nan
        return out

    def operator(self) -> tuple[np.ndarray, np.ndarray]:
        """Raw-coordinate operator T_K (k_K x l, standardised-target units) and composed intercept."""
        T = (self.prep.V / self.prep.sd[:, None]) @ np.nan_to_num(self.W)
        return T, self.c - self.prep.mu @ T


def _score(pred: np.ndarray, true: np.ndarray, is_bool: bool) -> float:
    if is_bool:
        return float(np.mean((pred - true) ** 2))      # Brier of raw scores
    return float(np.mean(np.abs(pred - true)))         # MAE in original units


def fit_ridge_nested(A_fit: np.ndarray, B_fit: np.ndarray, M_fit: np.ndarray, groups_fit: np.ndarray,
                     is_bool: np.ndarray, lambdas, n_inner: int, min_obs: int, var_frac: float, cap: int,
                     salt: str, A_all: np.ndarray | None = None) -> RidgeFit:
    """Per-target lambda by patient-grouped inner folds (SPECIFICATION.md 9.3), then refit on all fit rows."""
    n, l = B_fit.shape
    lambdas = list(lambdas)
    fold = inner_folds(groups_fit, n_inner, salt)
    scores = np.zeros((len(lambdas), n_inner, l))
    oof_by_lam = np.full((len(lambdas), n, l), np.nan)
    mean_mae = np.full((n_inner, l), np.nan)
    inner_models = []
    fitted = M_fit.sum(axis=0) >= min_obs
    for q in range(n_inner):
        tr, va = fold != q, fold == q
        prep = fit_latent(A_fit[tr], var_frac, cap)
        tpq = fit_targets(B_fit[tr], M_fit[tr], is_bool)
        Ztr, Zva = prep.transform(A_fit[tr]), prep.transform(A_fit[va])
        Wq = np.zeros((len(lambdas), prep.rank, l)); cq = np.zeros((len(lambdas), l))
        for j in np.flatnonzero(fitted):
            otr = M_fit[tr, j]; ova = M_fit[va, j]
            if otr.sum() < 2:
                continue
            ytr = tpq.fwd(B_fit[tr][otr])[:, j]
            path = ridge_path(Ztr[otr], ytr, lambdas)
            for li, (w, c) in enumerate(path):
                Wq[li, :, j], cq[li, j] = w, c
                pv = (Zva @ w + c) * tpq.s[j] + tpq.mu[j]
                oof_by_lam[li, np.flatnonzero(va), j] = pv
                if ova.any():
                    scores[li, q, j] = _score(pv[ova], B_fit[va][ova, j], bool(is_bool[j]))
                else:
                    scores[li, q, j] = np.nan
            if ova.any():
                mean_mae[q, j] = float(np.mean(np.abs(B_fit[tr][otr, j].mean() - B_fit[va][ova, j])))
        inner_models.append((prep, tpq, Wq, cq))
    mean_scores = np.nanmean(scores, axis=1)
    lam_idx = np.zeros(l, dtype=int)
    for j in range(l):
        col = mean_scores[:, j]
        if not np.isfinite(col).any():
            continue
        best = np.nanmin(col)
        cand = np.flatnonzero(np.isclose(col, best, rtol=1e-12, atol=0) | (col == best))
        lam_idx[j] = int(cand.max())                   # ties -> larger lambda
    lam = np.asarray(lambdas)[lam_idx]
    oof = np.stack([oof_by_lam[lam_idx[j], :, j] for j in range(l)], axis=1)
    fold_mae = np.full((n_inner, l), np.nan)
    for q in range(n_inner):
        va = fold == q
        for j in np.flatnonzero(fitted):
            ova = M_fit[va, j]
            if ova.any():
                fold_mae[q, j] = float(np.mean(np.abs(oof[va][ova, j] - B_fit[va][ova, j])))
    # predictions of each inner mapper for every row (per-object stability test, SPECIFICATION.md 11.4)
    inner_all = None
    if A_all is not None:
        inner_all = np.full((n_inner, A_all.shape[0], l), np.nan)
        for q, (prep, tpq, Wq, cq) in enumerate(inner_models):
            Za = prep.transform(A_all)
            Wsel = np.stack([Wq[lam_idx[j], :, j] for j in range(l)], axis=1)
            csel = np.asarray([cq[lam_idx[j], j] for j in range(l)])
            inner_all[q] = tpq.inv(Za @ Wsel + csel)
            inner_all[q][:, ~fitted] = np.nan
    # final refit on all fit rows
    prep = fit_latent(A_fit, var_frac, cap)
    tp = fit_targets(B_fit, M_fit, is_bool)
    Z = prep.transform(A_fit)
    W = np.full((prep.rank, l), np.nan); c = np.full(l, np.nan)
    for j in np.flatnonzero(fitted):
        o = M_fit[:, j]
        (w, cj), = ridge_path(Z[o], tp.fwd(B_fit[o])[:, j], [lam[j]])
        W[:, j], c[j] = w, cj
    return RidgeFit(prep, tp, W, c, lam, fitted, mean_scores, oof, inner_all, fold_mae, mean_mae,
                    {"inner_fold_labels": fold, "rank": prep.rank, "explained": prep.explained})


def fit_mean(B_fit: np.ndarray, M_fit: np.ndarray) -> np.ndarray:
    return np.asarray([B_fit[M_fit[:, j], j].mean() if M_fit[:, j].any() else np.nan for j in range(B_fit.shape[1])])


def fit_pinv_all(A_fit: np.ndarray, B_fit: np.ndarray, M_fit: np.ndarray, keep: np.ndarray, fitted: np.ndarray):
    """Pseudoinverse per target on observed rows; targets sharing one observation pattern share the SVD."""
    l = B_fit.shape[1]
    X = A_fit[:, keep].astype(np.float64)
    coefs: dict[int, tuple[np.ndarray, float, np.ndarray]] = {}
    patterns: dict[bytes, list[int]] = {}
    for j in np.flatnonzero(fitted):
        patterns.setdefault(M_fit[:, j].tobytes(), []).append(j)
    for key, js in patterns.items():
        o = M_fit[:, js[0]]
        xbar = X[o].mean(axis=0)
        U, s, Vt = np.linalg.svd(X[o] - xbar, full_matrices=False)
        tol = max(X[o].shape) * EPS * s[0]
        inv = np.where(s > tol, 1.0 / np.where(s > tol, s, 1.0), 0.0)
        for j in js:
            y = B_fit[o, j]
            w = Vt.T @ (inv * (U.T @ (y - y.mean())))
            coefs[j] = (w, float(y.mean() - xbar @ w), keep)
    def predict(A: np.ndarray) -> np.ndarray:
        out = np.full((A.shape[0], l), np.nan)
        Xa = A[:, keep].astype(np.float64)
        for j, (w, c, _) in coefs.items():
            out[:, j] = Xa @ w + c
        return out
    return predict


# --------------------------------------------------------------------------- nonlinear comparator (9.4 d)

def fit_mlp(Z_tr: np.ndarray, Y_tr: np.ndarray, M_tr: np.ndarray, Z_va: np.ndarray | None, Y_va, M_va,
            lr: float, wd: float, seed: int, max_epochs: int, patience: int, batch: int, fixed_epochs: int | None = None,
            hidden=(128, 64), dropout: float = 0.1):
    """r -> 128 -> 64 -> l GELU MLP with masked, per-target count-normalised squared loss (standardised targets)."""
    import torch
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    r, l = Z_tr.shape[1], Y_tr.shape[1]
    net = torch.nn.Sequential(torch.nn.Linear(r, hidden[0]), torch.nn.GELU(), torch.nn.Dropout(dropout),
                              torch.nn.Linear(hidden[0], hidden[1]), torch.nn.GELU(), torch.nn.Dropout(dropout),
                              torch.nn.Linear(hidden[1], l)).double()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    Zt = torch.from_numpy(Z_tr); Yt = torch.from_numpy(np.nan_to_num(Y_tr)); Mt = torch.from_numpy(M_tr.astype(np.float64))
    cnt = Mt.sum(0).clamp(min=1)

    def loss_fn(pred, y, m):
        return (((pred - y) ** 2 * m).sum(0) / cnt).sum() / l

    def val_loss():
        if Z_va is None:
            return 0.0
        net.eval()
        with torch.no_grad():
            p = net(torch.from_numpy(Z_va))
            m = torch.from_numpy(M_va.astype(np.float64))
            c = m.sum(0).clamp(min=1)
            v = ((((p - torch.from_numpy(np.nan_to_num(Y_va))) ** 2) * m).sum(0) / c).sum() / l
        net.train()
        return float(v)

    best, best_state, best_ep, bad = np.inf, None, 0, 0
    epochs = fixed_epochs if fixed_epochs is not None else max_epochs
    n = Z_tr.shape[0]
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n, generator=g)
        for k in range(0, n, batch):
            idx = perm[k:k + batch]
            opt.zero_grad()
            loss_fn(net(Zt[idx]), Yt[idx], Mt[idx]).backward()
            opt.step()
        if fixed_epochs is None:
            v = val_loss()
            if v < best - 1e-9:
                best, best_ep, bad = v, ep + 1, 0
                best_state = {k: t.clone() for k, t in net.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
    if fixed_epochs is None and best_state is not None:
        net.load_state_dict(best_state)
    net.eval()

    def predict(Z: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return net(torch.from_numpy(Z)).numpy()
    return predict, best, best_ep
