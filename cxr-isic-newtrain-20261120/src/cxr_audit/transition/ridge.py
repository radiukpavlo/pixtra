"""Mask-aware ridge transition and the historical pseudoinverse (SPECIFICATION.md §9.2 "Historical pseudoinverse and
the preferred mask-aware ridge"; §9.3 "Leakage-controlled fitting per cell and seed"; E4-E6, E26).

S12 fits, per cell and seed, the full-train T and the cross-fitted T_k (T_k on E_k's latents of its own training rows,
applied to fold k), giving one out-of-fold B-hat for every train study (ADR-0004 decision 19; D37). The algorithm
works on in-memory arrays; reading the A/B tables and writing the artifacts is the stage's job. All decompositions run
in Float64 on the CPU. Logic ported from the pilot's transition module (``pilot/`` is never imported).
"""

from __future__ import annotations

import hashlib
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from cxr_audit.transition import transforms as tt
from cxr_audit.transition.preprocess import (
    Coordinates,
    apply_coordinates,
    fit_coordinates,
)

EPS = float(np.finfo(np.float64).eps)
LAMBDA_GRID = (0.0, 1.0e-6, 1.0e-4, 1.0e-2, 1.0e-1, 1.0, 10.0)   # configs/transition.yaml [PRESPEC]
MIN_OBSERVED = 10                                                # §9.1 [INHERITED, P5]
N_INNER = 4
EXCLUDED_FEW = "fewer_than_10_observed_rows"
EXCLUDED_CONSTANT = "constant_target_descriptive"


# ------------------------------------------------------------------------------------------------ ridge kernels (E5)
def ridge_path(Z: np.ndarray, y: np.ndarray, lambdas: Sequence[float]) -> list[tuple[np.ndarray, float]]:
    """Mean-loss ridge with an unpenalised intercept for every lambda, sharing one thin SVD of the centred rows.

    ``w = V diag(s / (s^2 + n lam)) U^T y_c`` and ``c = ybar - zbar w``; singular values below
    ``max(n, r) * eps * s_1`` are treated as zero, so ``lam = 0`` is the pseudoinverse.
    """

    Z = np.asarray(Z, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = Z.shape[0]
    zbar, ybar = Z.mean(axis=0), float(y.mean())
    u, s, vt = np.linalg.svd(Z - zbar, full_matrices=False)
    tol = max(n, Z.shape[1]) * EPS * (float(s[0]) if s.size else 0.0)
    s_eff = np.where(s > tol, s, 0.0)
    uty = u.T @ (y - ybar)
    out = []
    for lam in lambdas:
        den = s_eff ** 2 + n * float(lam)
        f = np.divide(s_eff, den, out=np.zeros_like(s_eff), where=den > 0)
        w = vt.T @ (f * uty)
        out.append((w, float(ybar - zbar @ w)))
    return out


def ridge_svd(Z: np.ndarray, y: np.ndarray, lam: float) -> tuple[np.ndarray, float]:
    """(w, c) of centred ridge by thin SVD, mean-loss convention (``n * lam`` on the normal equations)."""

    return ridge_path(Z, y, [lam])[0]


@dataclass
class MaskedRidge:
    """Per-target ridge in the coordinates it was given (no preprocessing): ``B_hat = A W + 1 c^T``."""

    W: np.ndarray                                   # p x l, NaN columns for excluded targets
    c: np.ndarray                                   # l
    lam: np.ndarray                                 # l
    excluded_targets: dict[int, str] = field(default_factory=dict)

    @property
    def fitted(self) -> np.ndarray:
        return np.array([j not in self.excluded_targets for j in range(self.c.size)])

    @property
    def intercept_raw(self) -> np.ndarray:
        """The intercept in the fitting coordinates (one centring only; never combined with another)."""

        return self.c


def _per_target(lam: float | Sequence[float], l: int) -> np.ndarray:
    lam_arr = np.broadcast_to(np.asarray(lam, dtype=np.float64), (l,)).copy()
    if (lam_arr < 0).any():
        raise ValueError("ridge penalties must be non-negative")
    return lam_arr


def _observed(B: np.ndarray, M: np.ndarray) -> np.ndarray:
    return np.asarray(M, dtype=bool) & np.isfinite(B)


def fit_masked_ridge(A: np.ndarray, B: np.ndarray, M: np.ndarray, lam: float | Sequence[float], *,
                     min_observed: int = MIN_OBSERVED) -> MaskedRidge:
    """Per-target ridge on observed rows (E4-E5); targets with fewer than 10 observed rows are excluded with a reason."""

    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    obs = _observed(B, M)
    l = B.shape[1]
    lam_arr = _per_target(lam, l)
    W = np.full((A.shape[1], l), np.nan)
    c = np.full(l, np.nan)
    excluded: dict[int, str] = {}
    for j in range(l):
        o = obs[:, j]
        if o.sum() < min_observed:
            excluded[j] = EXCLUDED_FEW
            continue
        W[:, j], c[j] = ridge_svd(A[o], B[o, j], lam_arr[j])
    return MaskedRidge(W=W, c=c, lam=lam_arr, excluded_targets=excluded)


def predict(fit: MaskedRidge, A: np.ndarray) -> np.ndarray:
    out = np.asarray(A, dtype=np.float64) @ np.nan_to_num(fit.W) + fit.c
    out[:, ~fit.fitted] = np.nan
    return out


def pseudoinverse_transition(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Historical ``T_hist = A_c^+ B_c`` on complete aligned rows (SVD cutoff ``max(n, p) * eps * s_max``)."""

    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    if not (np.isfinite(A).all() and np.isfinite(B).all()):
        raise ValueError("the historical pseudoinverse uses complete aligned rows only")
    u, s, vt = np.linalg.svd(A - A.mean(axis=0), full_matrices=False)
    tol = max(A.shape) * EPS * float(s[0])
    inv = np.where(s > tol, 1.0 / np.where(s > tol, s, 1.0), 0.0)
    return vt.T @ (inv[:, None] * (u.T @ (B - B.mean(axis=0))))


# ------------------------------------------------------------------------------------------- target scaling (E3)
@dataclass(frozen=True)
class TargetScaling:
    """Frozen typed transforms and standardisation, fitted on observed fitting rows."""

    kinds: tuple[str, ...]                          # bool, fraction or count per target
    transforms: tuple[str, ...]
    mu: np.ndarray
    s: np.ndarray
    constant: np.ndarray                            # bool: constant on the fitting rows (descriptive, not fitted)

    def forward(self, B: np.ndarray) -> np.ndarray:
        Y = np.full(B.shape, np.nan)
        for j, name in enumerate(self.transforms):
            Y[:, j] = (tt.get(name).forward(B[:, j]) - self.mu[j]) / self.s[j]
        return Y

    def inverse(self, Y: np.ndarray) -> np.ndarray:
        out = np.full(Y.shape, np.nan)
        for j, name in enumerate(self.transforms):
            out[:, j] = tt.get(name).inverse(self.s[j] * Y[:, j] + self.mu[j])
        return out


def fit_target_scaling(B: np.ndarray, M: np.ndarray, kinds: Sequence[str],
                       transforms: Sequence[str] | None = None) -> TargetScaling:
    """Booleans: ``mu = 0, s = 1``; fractions and counts: observed-fitting-row mean and SD of ``g_j(B)``.

    A target that is constant on its observed fitting rows keeps ``mu, s = 0, 1`` and is flagged: it is retained as
    descriptive and never fitted, because an artificial denominator would be needed to standardise it (§9.1).
    """

    B = np.asarray(B, dtype=np.float64)
    obs = _observed(B, M)
    kinds = tuple(kinds)
    names = tuple(transforms) if transforms is not None else tuple(tt.primary_for(k) for k in kinds)
    l = B.shape[1]
    mu, s, const = np.zeros(l), np.ones(l), np.zeros(l, dtype=bool)
    for j in range(l):
        v = tt.get(names[j]).forward(B[obs[:, j], j])
        if v.size and np.ptp(v) == 0:
            const[j] = True
            continue
        if kinds[j] == "bool" or v.size < 2:
            continue
        mu[j], s[j] = float(v.mean()), float(v.std(ddof=1))
    return TargetScaling(kinds=kinds, transforms=names, mu=mu, s=s, constant=const)


# ------------------------------------------------------------------------------------- nested lambda selection (§9.3)
def inner_fold_labels(groups: np.ndarray, n_inner: int = N_INNER, salt: str = "inner") -> np.ndarray:
    """Deterministic patient-grouped inner folds: patients ordered by SHA-256 of ``salt|patient``, dealt round-robin.

    Implementation reading: §9.3 prescribes patient-grouped inner folds but no assignment rule; this one depends only
    on the patient keys and the salt, never on outcomes.
    """

    groups = np.asarray(groups)
    order = sorted(np.unique(groups).tolist(), key=lambda g: hashlib.sha256(f"{salt}|{g}".encode()).hexdigest())
    lab = {g: i % n_inner for i, g in enumerate(order)}
    return np.asarray([lab[g] for g in groups.tolist()], dtype=int)


@dataclass
class Transition:
    """One frozen transition: coordinates, target scaling and per-target ridge in Z coordinates (E2, E3, E6)."""

    coords: Coordinates
    scaling: TargetScaling
    W: np.ndarray                                   # r x l (NaN columns for unfitted targets)
    c: np.ndarray                                   # l
    lam: np.ndarray                                 # l (selected per target; NaN if unfitted)
    excluded_targets: dict[int, str]
    inner_scores: np.ndarray | None = None          # n_lambda x l mean inner-validation score

    @property
    def fitted(self) -> np.ndarray:
        return np.array([j not in self.excluded_targets for j in range(self.c.size)])

    def standardized_scores(self, A: np.ndarray) -> np.ndarray:
        Y = apply_coordinates(self.coords, A) @ np.nan_to_num(self.W) + np.nan_to_num(self.c)
        Y[:, ~self.fitted] = np.nan
        return Y

    def predict_scores(self, A: np.ndarray) -> np.ndarray:
        """Raw continuous reconstructions in original units, ``g^{-1}(s y_hat + mu)`` (E6); no clipping (§9.5)."""

        out = self.scaling.inverse(self.standardized_scores(A))
        out[:, ~self.fitted] = np.nan
        return out

    def operator(self) -> tuple[np.ndarray, np.ndarray]:
        """``T_K = D_A^{-1} V_r W`` (k_K x l, standardised-target units) and the composed intercept ``c - mu_A T_K``."""

        T_K = (self.coords.V / self.coords.sd[:, None]) @ np.nan_to_num(self.W)
        return T_K, np.nan_to_num(self.c) - self.coords.mu @ T_K

    def raw_operator(self) -> tuple[np.ndarray, np.ndarray]:
        """The raw-coordinate operator (zeros in dropped columns) with the composed intercept (never both centrings)."""

        T_K, b = self.operator()
        T = np.zeros((self.coords.k_raw, T_K.shape[1]))
        T[self.coords.keep] = T_K
        return T, b


def _score(pred: np.ndarray, true: np.ndarray, kind: str) -> float:
    if kind == "bool":
        return float(np.mean((pred - true) ** 2))      # Brier of raw scores
    return float(np.mean(np.abs(pred - true)))         # MAE in original units


def _fit_one(A: np.ndarray, B: np.ndarray, obs: np.ndarray, kinds: Sequence[str],
             transforms: Sequence[str] | None) -> tuple[Coordinates, TargetScaling, np.ndarray, np.ndarray]:
    """Coordinates and target scaling fitted on one set of fitting rows, with Z and the standardised targets."""

    coords = fit_coordinates(A)
    scaling = fit_target_scaling(B, obs, kinds, transforms)
    return coords, scaling, apply_coordinates(coords, A), scaling.forward(B)


def fit_transition(A: np.ndarray, B: np.ndarray, M: np.ndarray, groups: np.ndarray, kinds: Sequence[str], *,
                   transforms: Sequence[str] | None = None, lambdas: Sequence[float] = LAMBDA_GRID,
                   n_inner: int = N_INNER, min_observed: int = MIN_OBSERVED, salt: str = "inner",
                   global_lambda: bool = False) -> Transition:
    """Per-target lambda by patient-grouped inner folds with fold-local preprocessing, then refit on all rows (§9.3).

    Inner score: MAE in original units (continuous targets), Brier of raw scores (Booleans); ties go to the larger
    lambda. ``global_lambda=True`` is the named sensitivity: one lambda chosen by the pooled masked score.
    """

    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    obs = _observed(B, M)
    kinds = tuple(kinds)
    l = B.shape[1]
    lambdas = tuple(float(x) for x in lambdas)
    fold = inner_fold_labels(groups, n_inner, salt)
    scores = np.full((len(lambdas), n_inner, l), np.nan)
    for q in range(n_inner):
        tr, va = fold != q, fold == q
        coords, scaling, Ztr, Ytr = _fit_one(A[tr], B[tr], obs[tr], kinds, transforms)
        Zva = apply_coordinates(coords, A[va])
        for j in range(l):
            otr, ova = obs[tr, j], obs[va, j]
            if otr.sum() < min_observed or scaling.constant[j] or not ova.any():
                continue
            for li, (w, cj) in enumerate(ridge_path(Ztr[otr], Ytr[otr, j], lambdas)):
                y_hat = Zva[ova] @ w + cj
                pred = tt.get(scaling.transforms[j]).inverse(scaling.s[j] * y_hat + scaling.mu[j])
                scores[li, q, j] = _score(pred, B[va][ova, j], kinds[j])
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # all-NaN columns stay NaN
        mean_scores = np.nanmean(scores, axis=1)
    lam_sel = np.full(l, np.nan)
    if global_lambda:
        pooled = np.nanmean(mean_scores, axis=1)
        if np.isfinite(pooled).any():
            lam_sel[:] = lambdas[_largest_argmin(pooled)]
    else:
        for j in range(l):
            if np.isfinite(mean_scores[:, j]).any():
                lam_sel[j] = lambdas[_largest_argmin(mean_scores[:, j])]
    coords, scaling, Z, Y = _fit_one(A, B, obs, kinds, transforms)
    W = np.full((coords.rank, l), np.nan)
    c = np.full(l, np.nan)
    excluded: dict[int, str] = {}
    for j in range(l):
        o = obs[:, j]
        if o.sum() < min_observed:
            excluded[j] = EXCLUDED_FEW
        elif scaling.constant[j]:
            excluded[j] = EXCLUDED_CONSTANT
        elif not np.isfinite(lam_sel[j]):
            excluded[j] = "no_inner_validation_rows"
        else:
            W[:, j], c[j] = ridge_svd(Z[o], Y[o, j], lam_sel[j])
    for j in excluded:
        lam_sel[j] = np.nan
    return Transition(coords=coords, scaling=scaling, W=W, c=c, lam=lam_sel, excluded_targets=excluded,
                      inner_scores=mean_scores)


def _largest_argmin(col: np.ndarray) -> int:
    best = np.nanmin(col)
    cand = np.flatnonzero(np.isfinite(col) & ((col == best) | np.isclose(col, best, rtol=1e-12, atol=0.0)))
    return int(cand.max())                           # ties -> larger lambda (configs/transition.yaml)


# -------------------------------------------------------------------------- full-train and cross-fitted fits (§9.3)
@dataclass
class TransitionSet:
    """S12 output for one cell and seed (arrays aligned to the caller's row order)."""

    full: Transition
    crossfit: dict[int, Transition]                 # fold k -> T_k
    bhat_cf: np.ndarray                             # n_train x l: exactly one out-of-fold row per train study (E26)
    encoder_conditional_oof: np.ndarray             # n_train x l: diagnostic ledger of the full-train encoder
    oof_fold_of_row: np.ndarray                     # fold k(i) of each train row
    encoder_conditional: dict[int, Transition] = field(default_factory=dict)   # fold f -> t_f on A_full (§11.4)


FULL_SALT = "full|inner"                         # the inner-fold salt of the full-train transition T (§9.3)


def fit_full_transition(A_full: np.ndarray, B: np.ndarray, M: np.ndarray, groups: np.ndarray, kinds: Sequence[str], *,
                        transforms: Sequence[str] | None = None, lambdas: Sequence[float] = LAMBDA_GRID,
                        n_inner: int = N_INNER, min_observed: int = MIN_OBSERVED) -> Transition:
    """The full-train transition T of §9.3 (SPEC l.1064, l.1077): fitted on the full-train encoder's latents of all
    train rows only, with patient-grouped inner folds salted :data:`FULL_SALT`. Both S12 paths call it, so the joint
    path's T and the full-train-only path's T (PI FINAL 20261111-1923 item 1) are one computation; it reads nothing
    from the cross-fit track. The two Ts are identical when the paths pass the same rows, that is when all six train
    tables hold the same rows (PI FINAL 20261111-2035, Q10 = (A)); otherwise the joint path passes the six-table
    intersection and the full-train-only path the full table's rows, a documented exception. :func:`fit_transition` keeps no state between calls (its inner folds depend only on the
    patient keys and the salt)."""

    return fit_transition(A_full, B, M, groups, kinds, salt=FULL_SALT, transforms=transforms, lambdas=lambdas,
                          n_inner=n_inner, min_observed=min_observed)


def fit_transitions(A_full: np.ndarray, A_cf: Mapping[int, np.ndarray], B: np.ndarray, M: np.ndarray,
                    groups: np.ndarray, folds: np.ndarray, kinds: Sequence[str], *,
                    transforms: Sequence[str] | None = None, lambdas: Sequence[float] = LAMBDA_GRID,
                    n_inner: int = N_INNER, min_observed: int = MIN_OBSERVED) -> TransitionSet:
    """The nested procedure of §9.3 on the train split of one cell and seed.

    ``A_full`` holds the full-train encoder's latents of every train row; ``A_cf[k]`` holds the cross-fitted encoder
    ``E_k``'s latents of every train row (its training rows and its held-out fold k). ``folds`` is the frozen outer
    fold of each row and ``groups`` its patient key; every row of a patient must share one fold.
    """

    B = np.asarray(B, dtype=np.float64)
    folds = np.asarray(folds)
    groups = np.asarray(groups)
    n, l = B.shape
    if A_full.shape[0] != n or groups.shape[0] != n or folds.shape[0] != n:
        raise ValueError("A, B, groups and folds must be aligned row for row")
    for g in np.unique(groups):
        if np.unique(folds[groups == g]).size != 1:
            raise ValueError(f"patient {g!r} spans outer folds; the fold manifest must be patient-grouped")
    fold_ids = sorted(np.unique(folds).tolist())
    if sorted(A_cf) != fold_ids:
        raise ValueError(f"cross-fitted latents for folds {sorted(A_cf)} do not match the manifest {fold_ids}")
    kw = {"transforms": transforms, "lambdas": lambdas, "n_inner": n_inner, "min_observed": min_observed}
    # encoder-conditional diagnostic ledger: out of fold conditional on the frozen full-train encoder
    ledger = np.full((n, l), np.nan)
    encoder_conditional: dict[int, Transition] = {}
    for f in fold_ids:
        tr, ho = folds != f, folds == f
        t_f = fit_transition(A_full[tr], B[tr], M[tr], groups[tr], kinds, salt=f"outer{f}|inner", **kw)
        encoder_conditional[f] = t_f
        ledger[ho] = t_f.predict_scores(A_full[ho])
    full = fit_full_transition(A_full, B, M, groups, kinds, **kw)
    # cross-fitted transitions (D37): T_k on E_k's own training rows, applied to fold k
    crossfit: dict[int, Transition] = {}
    bhat_cf = np.full((n, l), np.nan)
    filled = np.zeros(n, dtype=int)
    for k in fold_ids:
        A_k = np.asarray(A_cf[k], dtype=np.float64)
        if A_k.shape[0] != n:
            raise ValueError(f"A_cf[{k}] is not aligned with the train rows")
        rows_k, fold_k = folds != k, folds == k
        t_k = fit_transition(A_k[rows_k], B[rows_k], M[rows_k], groups[rows_k], kinds, salt=f"cf{k}|inner", **kw)
        crossfit[k] = t_k
        bhat_cf[fold_k] = t_k.predict_scores(A_k[fold_k])
        filled[fold_k] += 1
    if not (filled == 1).all():
        raise AssertionError("every train study must have exactly one out-of-fold reconstruction")
    return TransitionSet(full=full, crossfit=crossfit, bhat_cf=bhat_cf, encoder_conditional_oof=ledger,
                         oof_fold_of_row=folds.copy(), encoder_conditional=encoder_conditional)


def ensemble_scores(crossfit: Mapping[int, Transition], A_cf_rows: Mapping[int, np.ndarray]) -> np.ndarray:
    """``B_hat^ens``: the B-space mean of the five ``T_k`` reconstructions of rows outside train (E26).

    Averages are taken over continuous scores before any symbolic decoding, never over latents.
    """

    if sorted(crossfit) != sorted(A_cf_rows):
        raise ValueError("one latent matrix per cross-fitted transition is required")
    preds = [crossfit[k].predict_scores(A_cf_rows[k]) for k in sorted(crossfit)]
    return np.mean(np.stack(preds), axis=0)


def transition_fit(**options) -> dict:
    """S12 ``transition-fit``: reads A and B, writes T, T_k and the reconstructions (:mod:`cxr_audit.stageio`). With
    ``--nonlinear-comparator`` it instead runs the §9.4(d) comparator on the rows of an existing S12 fit
    (:mod:`cxr_audit.stageio.nonlinear`), so S12 itself never waits on the comparator's settings hold. With
    ``--full-train-only`` it runs the full-train-only path of PI FINAL 20261111-1923 items 1-2
    (:func:`cxr_audit.stageio.fitting.transition_full_train_only_stage`). The path is chosen only by that explicit flag:
    the joint path never falls back to it when fold tables are missing or unreadable, and a request naming both the
    full-train-only path and the comparator is refused before anything is read."""

    full_train_only = options.pop("full_train_only", False)
    if full_train_only and options.get("nonlinear_comparator"):
        from cxr_audit.stageio.contract import ContractError

        raise ContractError("--full-train-only and --nonlinear-comparator name two different S12 invocations; "
                            "nothing read")                                  # the CLI exits 4, refused
    if full_train_only:
        if options.pop("nonlinear_settings", None) is not None:
            from cxr_audit.stageio.contract import ContractError

            raise ContractError("--nonlinear-settings needs --nonlinear-comparator")
        options.pop("nonlinear_comparator", None)
        from cxr_audit.stageio.fitting import transition_full_train_only_stage

        return transition_full_train_only_stage(**options)
    if options.pop("nonlinear_comparator", False):
        from cxr_audit.stageio.nonlinear import nonlinear_comparator_stage

        return nonlinear_comparator_stage(**options)
    if options.pop("nonlinear_settings", None) is not None:
        from cxr_audit.stageio.contract import ContractError

        raise ContractError("--nonlinear-settings needs --nonlinear-comparator")  # the CLI exits 4, refused
    from cxr_audit.stageio.fitting import transition_stage

    return transition_stage(**options)
