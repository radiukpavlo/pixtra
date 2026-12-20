"""Decision-span audit (ADR-0004 decision 9; SPECIFICATION.md §13.5.3, E31-E32; ``configs/v4/audits.yaml``
``decision_span``).

Question: does an audited head's decision direction lie in the span of the concept directions recovered by T?
Statistic (E31): the **held-out R^2** of the head logit regressed (OLS with intercept, fitted on train rows) on the
standardised reconstructions of the targets that pass the data-support gates, evaluated on internal test. The stage
passes the reduced latent coordinates ``Z`` (§9.1) as ``A`` and the transition coefficients ``W`` in those coordinates
as ``T``; the reconstruction is affine in ``Z``, so only ``span(W)`` matters. Null (E32): the same statistic for
``N_null >= 1,000`` Haar-random orthonormal bases of equal dimension in ``Z`` (QR of Gaussian matrices), seed 20260924;
the percentile ``pi = #{R^2_b <= R^2_span} / N_null`` and the one-sided p-value ``(1 + #{R^2_b >= R^2_span}) /
(1 + N_null)``, tested within family F8. Companion: ``eta``, the share of the head weight vector in ``Z`` coordinates
(``w~ = V_r^T D_A w_K``) outside ``col(W)``; no fixed cut-off (the sister project's eta <= 0.10 rule is not adopted).

The default null seed follows SPEC §13.5.3 (20260924); ``configs/v4/audits.yaml`` still records 20260906 as
``[proposed]``, a discrepancy listed for the PI. R^2 on the evaluation rows uses their own mean in the denominator
(``1 - SS_res / SS_tot``), so it can be negative. :func:`span_predictions` and :func:`weighted_r2` give the
patient-cluster bootstrap of R^2 over the evaluation rows with the train fit held fixed (§3.3, key secondary
estimand 6). Pure numpy core; the S17 wiring is :func:`cxr_audit.stageio.audit.decision_span`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

NULL_SEED = 20260924


@dataclass(frozen=True)
class DecisionSpanResult:
    r2: float
    dim: int
    n_subspaces: int
    null_mean: float
    null_q95: float
    null_max: float
    p_value: float
    full_span: bool          # dim >= rank of A: the test is uninformative
    percentile: float = float("nan")   # pi of E32

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _design(F: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(len(F)), F])


def held_out_r2(F_fit: np.ndarray, y_fit: np.ndarray, F_eval: np.ndarray, y_eval: np.ndarray) -> float:
    """OLS of ``y`` on ``[1, F]`` fitted on the fit rows; R^2 on the evaluation rows."""

    F_fit, F_eval = np.atleast_2d(np.asarray(F_fit, float)), np.atleast_2d(np.asarray(F_eval, float))
    y_fit, y_eval = np.asarray(y_fit, float), np.asarray(y_eval, float)
    if len(F_fit) != len(y_fit) or len(F_eval) != len(y_eval) or F_fit.shape[1] != F_eval.shape[1]:
        raise ValueError("shape mismatch between features and logits")
    coef, *_ = np.linalg.lstsq(_design(F_fit), y_fit, rcond=None)
    resid = y_eval - _design(F_eval) @ coef
    ss_tot = float(((y_eval - y_eval.mean()) ** 2).sum())
    if ss_tot == 0.0:
        raise ValueError("the evaluation logits are constant; R^2 is undefined")
    return 1.0 - float((resid**2).sum()) / ss_tot


def span_r2(A_fit: np.ndarray, logit_fit: np.ndarray, A_eval: np.ndarray, logit_eval: np.ndarray,
            directions: np.ndarray) -> float:
    """Held-out R^2 of the logit on ``A @ directions`` (the reconstructed concepts when ``directions`` is T)."""

    D = np.asarray(directions, float)
    if D.ndim != 2 or D.shape[0] != np.asarray(A_fit).shape[1]:
        raise ValueError("directions must be (k, l) with k the latent dimension")
    return held_out_r2(np.asarray(A_fit, float) @ D, logit_fit, np.asarray(A_eval, float) @ D, logit_eval)


def random_subspace_null(A_fit: np.ndarray, logit_fit: np.ndarray, A_eval: np.ndarray, logit_eval: np.ndarray,
                         dim: int, n_subspaces: int, seed: int) -> np.ndarray:
    """Held-out R^2 for ``n_subspaces`` random ``dim``-dimensional subspaces of A-space."""

    k = np.asarray(A_fit).shape[1]
    if not 1 <= dim <= k:
        raise ValueError(f"subspace dimension {dim} outside 1..{k}")
    rng = np.random.default_rng(seed)
    out = np.empty(n_subspaces)
    for i in range(n_subspaces):
        q, _ = np.linalg.qr(rng.standard_normal((k, dim)))
        out[i] = span_r2(A_fit, logit_fit, A_eval, logit_eval, q)
    return out


def decision_span_audit(A_fit: np.ndarray, logit_fit: np.ndarray, A_eval: np.ndarray, logit_eval: np.ndarray,
                        T: np.ndarray, *, n_subspaces: int = 1000, seed: int = NULL_SEED) -> DecisionSpanResult:
    T = np.asarray(T, float)
    dim = int(np.linalg.matrix_rank(T))
    if dim < 1:
        raise ValueError("T has rank 0")
    r2 = span_r2(A_fit, logit_fit, A_eval, logit_eval, T)
    null = random_subspace_null(A_fit, logit_fit, A_eval, logit_eval, dim, n_subspaces, seed)
    return DecisionSpanResult(r2=r2, dim=dim, n_subspaces=n_subspaces, null_mean=float(null.mean()),
                              null_q95=float(np.quantile(null, 0.95)), null_max=float(null.max()),
                              p_value=float((1 + int((null >= r2).sum())) / (n_subspaces + 1)),
                              percentile=float((null <= r2).mean()),
                              full_span=dim >= int(np.linalg.matrix_rank(np.asarray(A_fit, float))))


def head_direction_in_z(V: np.ndarray, sd: np.ndarray, w_kept: np.ndarray) -> np.ndarray:
    """``w~ = V_r^T D_A w_K`` for ``z = ((a_K - mu) / sd) V_r`` (``cxr_audit.transition.preprocess.Coordinates``)."""

    return np.asarray(V, float).T @ (np.asarray(w_kept, float) * np.asarray(sd, float))


def eta_outside_span(w_z: np.ndarray, W: np.ndarray) -> float:
    """``eta = ||(I - P_W) w~|| / ||w~||``: the share of the head direction outside the column space of ``W``."""

    w_z = np.asarray(w_z, float)
    nrm = np.linalg.norm(w_z)
    if nrm == 0:
        return float("nan")
    u, s, _ = np.linalg.svd(np.asarray(W, float), full_matrices=False)
    q = u[:, s > s.max() * max(np.shape(W)) * np.finfo(float).eps] if s.size and s.max() > 0 else u[:, :0]
    return float(np.linalg.norm(w_z - q @ (q.T @ w_z)) / nrm)


def span_predictions(A_fit: np.ndarray, logit_fit: np.ndarray, A_eval: np.ndarray, directions: np.ndarray) -> np.ndarray:
    """Evaluation-row predictions of the OLS of the logit on ``[1, A @ directions]`` fitted on the fit rows."""

    D = np.asarray(directions, float)
    F_fit, F_eval = np.asarray(A_fit, float) @ D, np.asarray(A_eval, float) @ D
    coef, *_ = np.linalg.lstsq(_design(F_fit), np.asarray(logit_fit, float), rcond=None)
    return _design(F_eval) @ coef


def weighted_r2(y: np.ndarray, yhat: np.ndarray, w: np.ndarray | None = None) -> float:
    """``1 - sum w (y - yhat)^2 / sum w (y - ybar_w)^2`` (row weights, e.g. patient-draw counts); ``NaN`` when the
    weighted logits are constant."""

    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    w = np.ones(y.size) if w is None else np.asarray(w, float)
    total = w.sum()
    if total <= 0:
        return float("nan")
    ss_tot = float((w * (y - (w * y).sum() / total) ** 2).sum())
    return float("nan") if ss_tot <= 0 else 1.0 - float((w * (y - yhat) ** 2).sum()) / ss_tot


def decision_span_stage(**options: Any) -> Any:
    """S17 wiring (per cell and audited head, frozen T and held-out rows): run by ``evaluate --split test``."""

    from cxr_audit.eval.estimands import evaluate

    return evaluate(**{**options, "split": options.get("split") or "test"})
