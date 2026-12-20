"""ETM: equivariant transition (SPECIFICATION.md §10 "ETM branch and transformation policy"; ``configs/etm.yaml``;
required from v4, ADR-0004 decision 9).

Column-major vectorisation, the stacked fidelity/symmetry/ridge linear operator and its adjoint (LSQR), analytic
translation and rotation actions on the homogeneous box vector (E7, E8), formal generators from central differences
(E9) fitted by ridge with the homogeneous row fixed at zero, the objective (E10), commutator norms, the finite-action
defect (E11), the Pareto selection of §10.4, the laterality flip diagnostic (§10.5) and the synthetic exact-action
benchmark. The perturbed forward passes are in :mod:`cxr_audit.extract.etm_passes`. The grid head is expected to
interact with translation equivariance below the 128-pixel block size (an ETM finding).

Operator. ``U = [U_f; e_{r+1}^T]`` with the constant row fixed. With ``P = [I_3; 0]`` the free part enters
``vec(U_f A_h^T) = (A_h ⊗ I_3) vec(U_f)`` and ``vec(P U_f J^A - J^B P U_f) = ((J^A)^T ⊗ P - I ⊗ J^B P) vec(U_f)``;
the fixed row contributes ``C_i = e_4 (e_{r+1}^T J^A_i) - (J^B_i e_4) e_{r+1}^T`` to the right-hand side. The blocks are
scaled ``1/sqrt(n)``, ``sqrt(gamma/q_G)`` and ``sqrt(lambda_ridge)`` so that the squared residual equals (E10) exactly;
the fourth fidelity row vanishes identically because ``A_h`` and ``B_h`` end in a constant 1.

Implementation readings (to confirm): the generator ridge penalises every free coefficient of ``J^A_i`` and its
penalty, like the ETM ridge, is chosen from the §9.3 grid by patient-grouped development folds (ties to the larger
value); ``epsilon_0 = 1e-12`` in (E11); a box union is decomposed into disjoint rectangles before an action; Pareto
ties go to the smaller ``gamma``; H7 is judged on the selected setting (≥ 30 % defect reduction at ≤ 5 % RMSE
degradation and better than the mean baseline).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.linalg import expm
from scipy.sparse.linalg import LinearOperator, lsqr

SECTION = "§10.3 Objective, vectorization and solver"
CANVAS = 512
GAMMA_GRID = (0.0, 0.001, 0.01, 0.1, 1.0, 10.0)
PENALTY_GRID = (0.0, 1e-6, 1e-4, 1e-2, 1e-1, 1.0, 10.0)
MAX_RMSE_DEGRADATION = 0.05
H7_DEFECT_REDUCTION = 0.30
ETA_DROP = 0.5
EPS0 = 1e-12
TRANSLATION_STEPS_PX = (1, 2)
LSQR_CONVERGED = (0, 1, 2, 4, 5)   # scipy lsqr istop: 3, 6 = ill-conditioned, 7 = iteration limit
ROTATION_STEPS_DEG = (0.5, 1.0)


def vec(M: Any) -> np.ndarray:
    """Column-major vectorisation."""

    return np.asarray(M).reshape(-1, order="F")


def unvec(v: Any, shape: tuple[int, int]) -> np.ndarray:
    return np.asarray(v).reshape(shape, order="F")


# --- geometry and analytic actions (§10.1, §10.2) -------------------------------------------------------------------

def _polygons(polygon: Any) -> list[np.ndarray]:
    if isinstance(polygon, np.ndarray) and polygon.ndim == 2:
        return [np.asarray(polygon, dtype=np.float64)]
    return [np.asarray(p, dtype=np.float64) for p in polygon]


def _single(polygon: Any) -> bool:
    return isinstance(polygon, np.ndarray) and polygon.ndim == 2


def _area_centroid(poly: np.ndarray) -> tuple[float, float, float]:
    x, y = poly[:, 0], poly[:, 1]
    xs, ys = np.roll(x, -1), np.roll(y, -1)
    cross = x * ys - xs * y
    a = cross.sum() / 2.0
    if a == 0:
        return 0.0, 0.0, 0.0
    return abs(a), float(((x + xs) * cross).sum() / (6 * a)), float(((y + ys) * cross).sum() / (6 * a))


def homogeneous_vector(polygon: Any, canvas: int = CANVAS) -> np.ndarray:
    """``b_h = (c_x, c_y, a, 1)`` (E7): area-weighted centroid normalised by the canvas, area fraction, constant.

    ``polygon`` is one (k, 2) vertex array in canvas pixels or a sequence of disjoint polygons.
    """

    parts = [_area_centroid(p) for p in _polygons(polygon)]
    area = sum(a for a, _, _ in parts)
    if area <= 0:
        raise ValueError("the homogeneous vector needs a nonempty support")
    cx = sum(a * x for a, x, _ in parts) / area
    cy = sum(a * y for a, _, y in parts) / area
    return np.array([cx / canvas, cy / canvas, area / canvas ** 2, 1.0])


def disjoint_rectangles(boxes: Sequence[Sequence[float]]) -> list[np.ndarray]:
    """The union of ``[x0, y0, x1, y1]`` boxes as disjoint rectangle polygons (coordinate compression)."""

    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    xs, ys = np.unique(b[:, [0, 2]]), np.unique(b[:, [1, 3]])
    out = []
    for i in range(xs.size - 1):
        for j in range(ys.size - 1):
            mx, my = (xs[i] + xs[i + 1]) / 2, (ys[j] + ys[j + 1]) / 2
            if ((b[:, 0] <= mx) & (mx <= b[:, 2]) & (b[:, 1] <= my) & (my <= b[:, 3])).any():
                out.append(np.array([[xs[i], ys[j]], [xs[i + 1], ys[j]], [xs[i + 1], ys[j + 1]], [xs[i], ys[j + 1]]]))
    return out


def translate(polygon: Any, dx: float, dy: float) -> Any:
    moved = [p + np.array([dx, dy]) for p in _polygons(polygon)]
    return moved[0] if _single(polygon) else moved


def rotate(polygon: Any, theta: float, center: tuple[float, float]) -> Any:
    """Rotation by ``theta`` radians about ``center``, ``p' = c + R(theta)(p - c)`` (the sense of E8)."""

    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s], [s, c]])
    ctr = np.asarray(center, dtype=np.float64)
    moved = [(p - ctr) @ R.T + ctr for p in _polygons(polygon)]
    return moved[0] if _single(polygon) else moved


def translation_generators() -> tuple[np.ndarray, np.ndarray]:
    """``J^B_x = E_{1,4}``, ``J^B_y = E_{2,4}`` (normalised canvas units)."""

    jx, jy = np.zeros((4, 4)), np.zeros((4, 4))
    jx[0, 3] = jy[1, 3] = 1.0
    return jx, jy


def rotation_generator(center: tuple[float, float] = (0.5, 0.5)) -> np.ndarray:
    """``J^B_theta`` of (E8) about the normalised centre ``(c_0x, c_0y)``."""

    c0x, c0y = center
    J = np.zeros((4, 4))
    J[0, 1], J[0, 3], J[1, 0], J[1, 3] = -1.0, c0y, 1.0, -c0x
    return J


def action_matrix(J: np.ndarray, t: float) -> np.ndarray:
    """Finite action ``rho_B(g) = exp(t J)``."""

    return expm(t * np.asarray(J, dtype=np.float64))


def semantic_families(canvas: int = CANVAS) -> dict[str, tuple[np.ndarray, list[float]]]:
    """Generator and declared finite steps (normalised units, radians) of each family (``configs/etm.yaml``)."""

    jx, jy = translation_generators()
    tr = [s * k / canvas for k in TRANSLATION_STEPS_PX for s in (1, -1)]
    rot = [s * float(np.deg2rad(d)) for d in ROTATION_STEPS_DEG for s in (1, -1)]
    return {"translation_x": (jx, tr), "translation_y": (jy, tr), "rotation": (rotation_generator(), rot)}


def reference_action_check(polygon: Any, canvas: int = CANVAS, tol: float = 1e-9) -> dict[str, bool]:
    """``b_h(g x) = rho_B(g) b_h(x)`` on a reference polygon for every family and step (§10.4: a failing family is
    blocked)."""

    b0 = homogeneous_vector(polygon, canvas)
    ok = {}
    for name, (J, steps) in semantic_families(canvas).items():
        good = True
        for t in steps:
            if name == "rotation":
                moved = rotate(polygon, t, (canvas / 2, canvas / 2))
            elif name == "translation_x":
                moved = translate(polygon, t * canvas, 0.0)
            else:
                moved = translate(polygon, 0.0, t * canvas)
            good &= bool(np.allclose(homogeneous_vector(moved, canvas), action_matrix(J, t) @ b0, atol=tol, rtol=0))
        ok[name] = good
    return ok


# --- formal generators (E9) -----------------------------------------------------------------------------------------

def central_difference(a_plus: np.ndarray, a_minus: np.ndarray, step: float) -> np.ndarray:
    return (np.asarray(a_plus, dtype=np.float64) - np.asarray(a_minus, dtype=np.float64)) / (2.0 * step)


def fit_generator(A_h: np.ndarray, dA: np.ndarray, penalty: float = 0.0) -> tuple[np.ndarray, float]:
    """Ridge fit of ``dA ≈ A_h (J^A)^T`` with the homogeneous last row of ``J^A`` fixed at zero; returns ``(J^A, eta)``.

    Mean-loss scaling: each free row minimises ``(1/n)||dA_i - A_h j_i||^2 + penalty ||j_i||^2``.
    """

    A_h = np.asarray(A_h, dtype=np.float64)
    dA = np.asarray(dA, dtype=np.float64)
    n, k = A_h.shape
    G = A_h.T @ A_h + n * penalty * np.eye(k)
    rows = np.linalg.lstsq(G, A_h.T @ dA[:, : k - 1], rcond=None)[0].T
    J = np.zeros((k, k))
    J[: k - 1] = rows
    denom = np.linalg.norm(dA)
    eta = float(np.linalg.norm(dA - A_h @ J.T) / denom) if denom > 0 else float("nan")
    return J, eta


def _fold_labels(groups: np.ndarray, n_folds: int, salt: str) -> np.ndarray:
    from cxr_audit.transition.ridge import inner_fold_labels

    return inner_fold_labels(groups, n_folds, salt)


def _largest_best(grid: Sequence[float], scores: Sequence[float]) -> float:
    best = min(scores)
    return float(max(p for p, s in zip(grid, scores, strict=True) if s <= best * (1 + 1e-12)))


def select_generator_penalty(A_h: np.ndarray, dA: np.ndarray, groups: Sequence, grid: Sequence[float] = PENALTY_GRID,
                             n_folds: int = 4, salt: str = "etm-generator") -> float:
    """Development-fold choice of the generator penalty by held-out squared error of ``dA`` (ties: larger)."""

    folds = _fold_labels(np.asarray(groups), n_folds, salt)
    scores = []
    for pen in grid:
        err = 0.0
        for f in np.unique(folds):
            tr, ho = folds != f, folds == f
            J, _ = fit_generator(A_h[tr], dA[tr], pen)
            err += float(((dA[ho] - A_h[ho] @ J.T) ** 2).sum())
        scores.append(err)
    return _largest_best(grid, scores)


# --- operator and solver (E10) --------------------------------------------------------------------------------------

_P = np.vstack([np.eye(3), np.zeros((1, 3))])


def build_operator(*, A_h: Any, J_A: Sequence[Any], J_B: Sequence[Any], gamma: float, ridge: float) -> LinearOperator:
    """Stacked LinearOperator on ``vec(U_f)`` (3 x (r+1) free rows) with tested forward and adjoint products."""

    A_h = np.asarray(A_h, dtype=np.float64)
    n, k = A_h.shape
    J_A = [np.asarray(j, dtype=np.float64) for j in J_A]
    J_B = [np.asarray(j, dtype=np.float64) for j in J_B]
    if len(J_A) != len(J_B):
        raise ValueError("each formal generator needs its semantic generator")
    q = len(J_A)
    s_fid = 1.0 / np.sqrt(n)
    s_sym = float(np.sqrt(gamma / q)) if q and gamma > 0 else 0.0
    s_rid = float(np.sqrt(ridge)) if ridge > 0 else 0.0
    m = 3 * n + (4 * k * q if s_sym else 0) + (3 * (k - 1) if s_rid else 0)

    def matvec(u):
        Uf = unvec(np.ravel(u), (3, k))
        out = [vec(Uf @ A_h.T) * s_fid]
        if s_sym:
            PU = _P @ Uf
            out += [vec(PU @ ja - jb @ PU) * s_sym for ja, jb in zip(J_A, J_B, strict=True)]
        if s_rid:
            out.append(vec(Uf[:, : k - 1]) * s_rid)
        return np.concatenate(out)

    def rmatvec(y):
        y = np.ravel(y)
        G = unvec(y[: 3 * n], (3, n)) @ A_h * s_fid
        pos = 3 * n
        if s_sym:
            for ja, jb in zip(J_A, J_B, strict=True):
                Y = unvec(y[pos: pos + 4 * k], (4, k))
                G += s_sym * (_P.T @ Y @ ja.T - _P.T @ jb.T @ Y)
                pos += 4 * k
        if s_rid:
            G[:, : k - 1] += s_rid * unvec(y[pos: pos + 3 * (k - 1)], (3, k - 1))
        return vec(G)

    return LinearOperator((m, 3 * k), matvec=matvec, rmatvec=rmatvec, dtype=np.float64)


def system_rhs(B_h: np.ndarray, J_A: Sequence[np.ndarray], J_B: Sequence[np.ndarray], gamma: float, ridge: float,
               k: int) -> np.ndarray:
    """Right-hand side of the stacked system (the fixed constant row moved across)."""

    n = B_h.shape[0]
    parts = [vec(np.asarray(B_h, dtype=np.float64)[:, :3].T) / np.sqrt(n)]
    q = len(J_A)
    if q and gamma > 0:
        s = np.sqrt(gamma / q)
        e4, ek = np.eye(4)[3], np.eye(k)[k - 1]
        parts += [-s * vec(np.outer(e4, np.asarray(ja)[k - 1]) - np.outer(np.asarray(jb)[:, 3], ek))
                  for ja, jb in zip(J_A, J_B, strict=True)]
    if ridge > 0:
        parts.append(np.zeros(3 * (k - 1)))
    return np.concatenate(parts)


def full_operator_matrix(Uf: np.ndarray) -> np.ndarray:
    """``U = [U_f; e_{r+1}^T]``."""

    k = Uf.shape[1]
    return np.vstack([Uf, np.eye(k)[k - 1]])


def objective(U: np.ndarray, A_h: np.ndarray, B_h: np.ndarray, J_A: Sequence[np.ndarray],
              J_B: Sequence[np.ndarray], gamma: float, ridge: float) -> float:
    """(E10) evaluated directly."""

    n = A_h.shape[0]
    val = float(np.sum((B_h.T - U @ A_h.T) ** 2) / n) + ridge * float(np.sum(U[:3, :-1] ** 2))
    if len(J_A) and gamma > 0:
        val += gamma / len(J_A) * sum(float(np.sum((U @ ja - jb @ U) ** 2)) for ja, jb in zip(J_A, J_B, strict=True))
    return val


@dataclass
class ETMFit:
    U: np.ndarray                      # 4 x (r+1), last row e_{r+1}^T
    gamma: float
    ridge: float
    istop: int
    iterations: int
    residual_norm: float
    atol: float
    btol: float

    def predict(self, A_h: np.ndarray) -> np.ndarray:
        return np.asarray(A_h, dtype=np.float64) @ self.U.T


def fit_etm(A_h: np.ndarray, B_h: np.ndarray, J_A: Sequence[np.ndarray], J_B: Sequence[np.ndarray], *,
            gamma: float, ridge: float, atol: float = 1e-12, btol: float = 1e-12,
            iter_lim: int | None = None) -> ETMFit:
    """Minimise (E10) by LSQR on the stacked operator (no materialised Kronecker matrix)."""

    A_h = np.asarray(A_h, dtype=np.float64)
    B_h = np.asarray(B_h, dtype=np.float64)
    if not (np.allclose(A_h[:, -1], 1.0) and np.allclose(B_h[:, 3], 1.0)):
        raise ValueError("A_h and B_h must end in the homogeneous constant coordinate")
    k = A_h.shape[1]
    op = build_operator(A_h=A_h, J_A=J_A, J_B=J_B, gamma=gamma, ridge=ridge)
    res = lsqr(op, system_rhs(B_h, J_A, J_B, gamma, ridge, k), atol=atol, btol=btol,
               iter_lim=iter_lim or 20 * op.shape[1] + 1000)
    return ETMFit(full_operator_matrix(unvec(res[0], (3, k))), gamma, ridge, int(res[1]), int(res[2]),
                  float(res[3]), atol, btol)


def select_etm_ridge(A_h: np.ndarray, B_h: np.ndarray, groups: Sequence, grid: Sequence[float] = PENALTY_GRID,
                     n_folds: int = 4, salt: str = "etm-ridge") -> float:
    """Independent small ridge penalty at ``gamma = 0`` by development-fold geometric RMSE (ties: larger)."""

    folds = _fold_labels(np.asarray(groups), n_folds, salt)
    scores = []
    for lam in grid:
        sse = 0.0
        for f in np.unique(folds):
            tr, ho = folds != f, folds == f
            fit = fit_etm(A_h[tr], B_h[tr], [], [], gamma=0.0, ridge=lam)
            sse += float(((fit.predict(A_h[ho])[:, :3] - B_h[ho, :3]) ** 2).sum())
        scores.append(sse)
    return _largest_best(grid, scores)


# --- metrics (§10.4) ------------------------------------------------------------------------------------------------

def commutator_norms(U: np.ndarray, J_A: Sequence[np.ndarray], J_B: Sequence[np.ndarray]) -> list[dict[str, float]]:
    """Unnormalised ``||U J^A - J^B U||_F`` and the scale-normalised norm of P3 Eq. 28."""

    out = []
    nU = np.linalg.norm(U)
    for ja, jb in zip(J_A, J_B, strict=True):
        raw = float(np.linalg.norm(U @ ja - jb @ U))
        den = nU * np.linalg.norm(ja) + np.linalg.norm(jb) * nU
        out.append({"commutator": raw, "normalized": raw / den if den > 0 else float("nan")})
    return out


def finite_action_defect(bhat_gx: np.ndarray, bhat_x: np.ndarray, b_x: np.ndarray, rho: np.ndarray,
                         eps0: float = EPS0) -> float:
    """(E11) over rows: ``sum ||bhat(gx) - rho bhat(x)||^2 / (sum ||rho b(x)||^2 + eps0)``."""

    num = float(np.sum((np.asarray(bhat_gx) - np.asarray(bhat_x) @ rho.T) ** 2))
    return num / (float(np.sum((np.asarray(b_x) @ rho.T) ** 2)) + eps0)


def geometric_rmse(B_hat: np.ndarray, B_h: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(B_hat)[:, :3] - np.asarray(B_h)[:, :3]) ** 2)))


def lie_bracket_compatibility(J_A: Sequence[np.ndarray], J_B: Sequence[np.ndarray]) -> list[dict[str, Any]]:
    """For each generator pair, the semantic bracket's structure constants on span{J^B} and the relative residual of the
    formal bracket against the same combination of ``J^A`` (a diagnostic)."""

    out = []
    basis_b = np.column_stack([vec(j) for j in J_B])
    for i in range(len(J_B)):
        for j in range(i + 1, len(J_B)):
            br_b = J_B[i] @ J_B[j] - J_B[j] @ J_B[i]
            c = np.linalg.lstsq(basis_b, vec(br_b), rcond=None)[0]
            br_a = J_A[i] @ J_A[j] - J_A[j] @ J_A[i]
            comb = sum(ck * ja for ck, ja in zip(c, J_A, strict=True))
            den = np.linalg.norm(br_a) + np.linalg.norm(comb)
            out.append({"pair": (i, j), "structure_constants": c.tolist(),
                        "semantic_closure_residual": float(np.linalg.norm(basis_b @ c - vec(br_b))),
                        "relative_residual": float(np.linalg.norm(br_a - comb) / den) if den > 0 else 0.0})
    return out


@dataclass
class Selection:
    status: str                         # "SELECTED" or "NOT_MET"
    gamma: float | None
    h7_supported: bool
    rows: list[dict] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)


def _degradation(rmse: float, base: float) -> float:
    """Relative RMSE increase over ``gamma = 0``; over a zero baseline only a zero RMSE is not a degradation."""

    if base > 0:
        return (rmse - base) / base
    return 0.0 if rmse <= 0 else float("inf")


def select_gamma(settings: Sequence[Mapping[str, float]], mean_baseline_rmse: float,
                 max_degradation: float = MAX_RMSE_DEGRADATION, h7_reduction: float = H7_DEFECT_REDUCTION) -> Selection:
    """§10.4 Pareto rule: among settings whose development geometric RMSE degrades by ≤ 5 % relative to ``gamma = 0``,
    minimise the finite-action defect; ETM must beat the mean baseline. Each setting gives ``gamma``, ``rmse`` and
    ``defect``, and optionally the LSQR stop code ``istop``.

    Acceptance boundary (review of 18 October): a positive RMSE over a zero ``gamma = 0`` RMSE is an infinite
    degradation, never admissible; a setting whose LSQR stop code is not in :data:`LSQR_CONVERGED` (an ill-conditioned
    or iteration-limited solve) is not admissible either, and an unconverged ``gamma = 0`` fit leaves no reference, so
    nothing is selected.
    """

    rows = sorted(({k: float(v) for k, v in s.items()} for s in settings), key=lambda r: r["gamma"])
    base = next((r for r in rows if r["gamma"] == 0.0), None)
    if base is None:
        raise ValueError("the grid must contain gamma = 0")
    for r in rows:
        r["converged"] = "istop" not in r or int(r["istop"]) in LSQR_CONVERGED
        r["rmse_relative_degradation"] = _degradation(r["rmse"], base["rmse"])
        r["defect_reduction"] = 1.0 - r["defect"] / base["defect"] if base["defect"] > 0 else 0.0
        r["admissible"] = bool(r["converged"] and base["converged"]
                               and r["rmse_relative_degradation"] <= max_degradation)
    if not base["converged"]:
        return Selection("NOT_MET", None, False, rows, ["GAMMA_ZERO_FIT_NOT_CONVERGED", "H7_CRITERION_NOT_MET"])
    chosen = min((r for r in rows if r["admissible"]), key=lambda r: (r["defect"], r["gamma"]))
    reasons = []
    if not chosen["rmse"] < mean_baseline_rmse:
        reasons.append("DOES_NOT_BEAT_MEAN_BASELINE")
    h7 = chosen["gamma"] > 0 and chosen["defect_reduction"] >= h7_reduction and not reasons
    if not h7:
        reasons.append("H7_CRITERION_NOT_MET")
    status = "NOT_MET" if "DOES_NOT_BEAT_MEAN_BASELINE" in reasons else "SELECTED"
    return Selection(status, chosen["gamma"], bool(h7), rows, reasons)


# --- laterality flip diagnostic (§10.5) -----------------------------------------------------------------------------

def flip_permutation(targets: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """``P_LR``: the index swapping every ``left``/``right`` target pair, and the mask of ``box_centroid_x`` (``1 - x``)."""

    pos = {t: i for i, t in enumerate(targets)}
    perm = np.arange(len(targets))
    for t, i in pos.items():
        tokens = t.split("_")
        if "left" in tokens or "right" in tokens:
            other = "_".join({"left": "right", "right": "left"}.get(tok, tok) for tok in tokens)
            if other not in pos:
                raise ValueError(f"{t} has no lateral partner {other}")
            perm[i] = pos[other]
    return perm, np.array([t == "box_centroid_x" for t in targets])


def flip_apply(b: np.ndarray, targets: Sequence[str]) -> np.ndarray:
    perm, mirror = flip_permutation(targets)
    out = np.asarray(b, dtype=np.float64)[:, perm].copy()
    out[:, mirror] = 1.0 - out[:, mirror]
    return out


def flip_defect(bhat_flip: np.ndarray, bhat: np.ndarray, targets: Sequence[str]) -> dict[str, np.ndarray]:
    """Per image: the flip defect ``||b(flip x) - P_LR b(x)|| / ||b(x)||`` and the invariance distance
    ``||b(flip x) - b(x)|| / ||b(x)||`` (a faithful transition has a small defect and is not flip-invariant)."""

    bhat = np.asarray(bhat, dtype=np.float64)
    bhat_flip = np.asarray(bhat_flip, dtype=np.float64)
    nrm = np.linalg.norm(bhat, axis=1)
    safe = np.where(nrm > 0, nrm, np.nan)
    return {"flip_defect": np.linalg.norm(bhat_flip - flip_apply(bhat, targets), axis=1) / safe,
            "invariance_distance": np.linalg.norm(bhat_flip - bhat, axis=1) / safe}


def laterality_agreement(cat_flip: Sequence[str], cat: Sequence[str]) -> float:
    """Share of images whose laterality category after flipping equals the mirrored category of the original."""

    swap = {"left": "right", "right": "left"}
    mirrored = [swap.get(c, c) for c in cat]
    if not mirrored:
        return float("nan")
    return float(np.mean([x == y for x, y in zip(cat_flip, mirrored, strict=True)]))


# --- synthetic exact-action benchmark -------------------------------------------------------------------------------

@dataclass
class BenchmarkResult:
    gamma: float
    defect_gamma0: float
    defect_gamma: float
    defect_relative_to_gamma0: float
    rmse_gamma0: float
    rmse_gamma: float
    rmse_relative_degradation: float
    generator_residuals: dict[str, float]
    commutators: list[dict[str, float]]
    lsqr_istop: int


def synthetic_exact_action_benchmark(seed: int, gamma: float, *, n: int = 400, ridge: float = 0.0,
                                     derivative_step: float = 1e-4) -> BenchmarkResult:
    """A planted problem with an exact linear action on the latents.

    ``z = [L b_f + o, nuisance]``; the nuisance is a fixed linear function of the centroid on the training rows
    (collinear), independent of it on the development rows, and does not move under the action. Least squares at
    ``gamma = 0`` spreads weight onto the nuisance; the symmetry penalty must recover the equivariant operator without
    losing development fidelity. Generators come from central differences on development rows (E9).
    """

    rng = np.random.default_rng(seed)
    L = np.linalg.qr(rng.normal(size=(3, 3)))[0] @ np.diag([1.0, 1.5, 2.0])
    o = rng.normal(size=3)
    N2 = np.linalg.qr(rng.normal(size=(2, 2)))[0] @ np.diag([1.0, 0.5])

    def boxes(m):
        return np.column_stack([rng.uniform(0.3, 0.7, m), rng.uniform(0.3, 0.7, m), rng.uniform(0.01, 0.1, m),
                                np.ones(m)])

    def latents(b_h, nuisance):
        return np.column_stack([b_h[:, :3] @ L.T + o, nuisance, np.ones(b_h.shape[0])])

    b_tr, b_dev = boxes(n), boxes(n)
    nu_dev = b_dev[:, :2] @ N2.T + 0.1 * rng.normal(size=(n, 2))
    A_tr, A_dev = latents(b_tr, b_tr[:, :2] @ N2.T), latents(b_dev, nu_dev)
    fams = semantic_families()
    J_B = [J for J, _ in fams.values()]
    J_A, eta = [], {}
    for name, (J, _) in fams.items():
        plus = latents(b_dev @ action_matrix(J, derivative_step).T, nu_dev)
        minus = latents(b_dev @ action_matrix(J, -derivative_step).T, nu_dev)
        ja, eta[name] = fit_generator(A_dev, central_difference(plus, minus, derivative_step))
        J_A.append(ja)

    def evaluate(fit):
        num = den = 0.0
        for J, steps in fams.values():
            for t in steps:
                rho = action_matrix(J, t)
                b_g = b_dev @ rho.T
                num += float(np.sum((fit.predict(latents(b_g, nu_dev)) - fit.predict(A_dev) @ rho.T) ** 2))
                den += float(np.sum(b_g ** 2))
        return geometric_rmse(fit.predict(A_dev), b_dev), num / (den + EPS0)

    r0, d0 = evaluate(fit_etm(A_tr, b_tr, J_A, J_B, gamma=0.0, ridge=ridge))
    fitg = fit_etm(A_tr, b_tr, J_A, J_B, gamma=gamma, ridge=ridge)
    rg, dg = evaluate(fitg)
    return BenchmarkResult(gamma, d0, dg, dg / d0 if d0 > 0 else float("nan"), r0, rg,
                           (rg - r0) / r0 if r0 > 0 else float("nan"), eta, commutator_norms(fitg.U, J_A, J_B),
                           fitg.istop)


def etm_stage(**options: Any) -> Any:
    """S15 ``etm`` stage entry over the perturbed latents and the frozen geometry (:mod:`cxr_audit.stageio`)."""

    from cxr_audit.stageio.evaluation import etm_stage as run

    return run(**options)
