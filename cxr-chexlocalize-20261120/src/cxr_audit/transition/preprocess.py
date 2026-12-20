"""Fitted coordinates of A (SPECIFICATION.md §9.1 "Dimensions, fitted coordinates and typed transforms"; E2):
zero-variance removal, training-row standardisation and the PCA basis, fitted on the fitting rows only and frozen.
Ported from the pilot's transition module (logic only; ``pilot/`` is never imported).

``Z = (A_K - 1 mu_A^T) D_A^{-1} V_r`` with ``K`` the columns of positive training SD, ``D_A = diag(s_A)`` and ``V_r``
the PCA basis of the smallest rank ``r`` retaining 99 % of the training variance, subject to ``r <= 128`` and
``r <= n_fit - 1`` [PRESPEC; caps 32 and 64 are sensitivities]. When a cap binds, the achieved variance is recorded.
All decompositions run in Float64 on the CPU.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

VARIANCE_FRACTION = 0.99
RANK_CAP = 128


@dataclass(frozen=True)
class Coordinates:
    """Frozen latent preprocessing: retained columns, standardisation and PCA basis."""

    k_raw: int
    keep: np.ndarray            # retained column indices K
    mu: np.ndarray              # training means of A_K
    sd: np.ndarray              # positive training SDs of A_K (ddof 1)
    V: np.ndarray               # k_K x r PCA basis
    explained: float            # training variance fraction retained by the r components
    cap_binds: bool             # True when r was limited by the cap or by n_fit - 1

    @property
    def rank(self) -> int:
        return int(self.V.shape[1])

    def to_dict(self) -> dict:
        return {"k_raw": self.k_raw, "k_kept": int(self.keep.size), "rank": self.rank,
                "explained_variance": self.explained, "cap_binds": self.cap_binds}


def _as_finite(A: np.ndarray) -> np.ndarray:
    A = np.asarray(A, dtype=np.float64)
    if A.ndim != 2:
        raise ValueError(f"A must be two-dimensional, got shape {A.shape}")
    if not np.isfinite(A).all():
        # a non-finite activation is an extraction failure: the caller excludes the row; no imputation (§9.1)
        raise ValueError("A contains non-finite values; exclude the failed rows before fitting or applying")
    return A


def fit_coordinates(A_train: np.ndarray, *, variance_fraction: float = VARIANCE_FRACTION,
                    rank_cap: int = RANK_CAP) -> Coordinates:
    """Fit the frozen coordinates on the fitting rows only."""

    A = _as_finite(A_train)
    n, k = A.shape
    if n < 2:
        raise ValueError("at least two fitting rows are needed")
    sd_all = A.std(axis=0, ddof=1)
    keep = np.flatnonzero(sd_all > 0)
    if keep.size == 0:
        raise ValueError("every column of A has zero training variance")
    mu = A[:, keep].mean(axis=0)
    sd = sd_all[keep]
    X = (A[:, keep] - mu) / sd
    _, s, vt = np.linalg.svd(X, full_matrices=False)
    ev = s ** 2
    cum = np.cumsum(ev) / ev.sum()
    r_var = int(np.searchsorted(cum, variance_fraction - 1e-12) + 1)
    r = min(r_var, rank_cap, n - 1, int(s.size))
    return Coordinates(k_raw=k, keep=keep, mu=mu, sd=sd, V=vt[:r].T.copy(), explained=float(cum[r - 1]),
                       cap_binds=r < r_var)


def apply_coordinates(coords: Coordinates, A: np.ndarray) -> np.ndarray:
    """``Z`` of E2 for any rows, with the frozen fitting-row objects."""

    A = _as_finite(A)
    if A.shape[1] != coords.k_raw:
        raise ValueError(f"A has {A.shape[1]} columns; the coordinates were fitted on {coords.k_raw}")
    return ((A[:, coords.keep] - coords.mu) / coords.sd) @ coords.V
