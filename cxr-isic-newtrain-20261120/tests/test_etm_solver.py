"""ETM maths beyond the v3 acceptance tests (SPECIFICATION.md §10.2-§10.5) on synthetic arrays only."""

from __future__ import annotations

import numpy as np
import pytest

from cxr_audit.audits.grid_attribution import union_area
from cxr_audit.etm import core


def _problem(seed=3, n=50, r=5, q=2):
    rng = np.random.default_rng(seed)
    A_h = np.column_stack([rng.normal(size=(n, r)), np.ones(n)])
    B_h = np.column_stack([rng.uniform(0.2, 0.8, size=(n, 2)), rng.uniform(0.01, 0.2, n), np.ones(n)])
    J_A = [rng.normal(size=(r + 1, r + 1)) for _ in range(q)]
    J_B = [core.rotation_generator(), core.translation_generators()[0]][:q]
    return rng, A_h, B_h, J_A, J_B


@pytest.mark.parametrize("gamma,ridge", [(0.0, 0.0), (0.7, 0.0), (0.7, 0.05), (0.0, 0.05)])
def test_stacked_residual_equals_the_objective(gamma, ridge):
    rng, A_h, B_h, J_A, J_B = _problem()
    k = A_h.shape[1]
    op = core.build_operator(A_h=A_h, J_A=J_A, J_B=J_B, gamma=gamma, ridge=ridge)
    Uf = rng.normal(size=(3, k))
    resid = op.matvec(core.vec(Uf)) - core.system_rhs(B_h, J_A, J_B, gamma, ridge, k)
    U = core.full_operator_matrix(Uf)
    assert float(resid @ resid) == pytest.approx(core.objective(U, A_h, B_h, J_A, J_B, gamma, ridge), rel=1e-12)


def test_lsqr_matches_the_dense_least_squares_solution():
    _, A_h, B_h, J_A, J_B = _problem()
    k = A_h.shape[1]
    gamma, ridge = 0.3, 0.01
    op = core.build_operator(A_h=A_h, J_A=J_A, J_B=J_B, gamma=gamma, ridge=ridge)
    dense = np.column_stack([op.matvec(e) for e in np.eye(op.shape[1])])
    u = np.linalg.lstsq(dense, core.system_rhs(B_h, J_A, J_B, gamma, ridge, k), rcond=None)[0]
    fit = core.fit_etm(A_h, B_h, J_A, J_B, gamma=gamma, ridge=ridge)
    np.testing.assert_allclose(fit.U[:3], core.unvec(u, (3, k)), atol=1e-8)
    np.testing.assert_array_equal(fit.U[3], np.eye(k)[k - 1])
    with pytest.raises(ValueError):
        core.fit_etm(A_h[:, :-1], B_h, [], [], gamma=0.0, ridge=0.0)


def test_analytic_actions_on_disjoint_rectangles():
    boxes = [[100, 120, 200, 220], [150, 180, 260, 300]]
    rects = core.disjoint_rectangles(boxes)
    area = sum(core._area_centroid(p)[0] for p in rects)
    assert area == pytest.approx(union_area(np.array(boxes, dtype=float)))
    assert all(core.reference_action_check(rects).values())
    b = core.homogeneous_vector(rects)
    moved = core.homogeneous_vector(core.translate(rects, 3.0, -2.0))
    np.testing.assert_allclose(moved - b, [3 / 512, -2 / 512, 0, 0], atol=1e-12)


def test_generator_fit_recovers_a_planted_generator_with_a_zero_last_row():
    rng = np.random.default_rng(4)
    n, k = 200, 6
    A_h = np.column_stack([rng.normal(size=(n, k - 1)), np.ones(n)])
    J = rng.normal(size=(k, k))
    J[-1] = 0
    J_hat, eta = core.fit_generator(A_h, A_h @ J.T)
    np.testing.assert_allclose(J_hat, J, atol=1e-10)
    assert eta < 1e-12 and not J_hat[-1].any()
    pen = core.select_generator_penalty(A_h, A_h @ J.T + 0.01 * rng.normal(size=(n, k)) * [1, 1, 1, 1, 1, 0],
                                        np.arange(n))
    assert pen in core.PENALTY_GRID


def test_pareto_selection_and_h7():
    rows = [{"gamma": 0.0, "rmse": 0.10, "defect": 0.20}, {"gamma": 0.1, "rmse": 0.103, "defect": 0.12},
            {"gamma": 1.0, "rmse": 0.104, "defect": 0.12}, {"gamma": 10.0, "rmse": 0.2, "defect": 0.01}]
    sel = core.select_gamma(rows, mean_baseline_rmse=0.15)
    assert sel.status == "SELECTED" and sel.gamma == 0.1 and sel.h7_supported
    weak = [dict(r, defect=0.18) if r["gamma"] else r for r in rows[:3]]
    sel = core.select_gamma(weak, mean_baseline_rmse=0.15)
    assert not sel.h7_supported and "H7_CRITERION_NOT_MET" in sel.reasons
    sel = core.select_gamma(rows, mean_baseline_rmse=0.09)
    assert sel.status == "NOT_MET" and "DOES_NOT_BEAT_MEAN_BASELINE" in sel.reasons
    with pytest.raises(ValueError):
        core.select_gamma(rows[1:], mean_baseline_rmse=0.15)


def test_zero_baseline_rmse_admits_only_zero_rmse():
    # review of 18 October: a positive RMSE cannot be a <= 5 % increase over zero
    sel = core.select_gamma([{"gamma": 0.0, "rmse": 0.0, "defect": 1.0}, {"gamma": 1.0, "rmse": 0.1, "defect": 0.1}],
                            mean_baseline_rmse=0.2)
    assert sel.gamma == 0.0 and not sel.h7_supported and sel.rows[1]["rmse_relative_degradation"] == float("inf")
    assert not sel.rows[1]["admissible"]
    sel = core.select_gamma([{"gamma": 0.0, "rmse": 0.0, "defect": 1.0}, {"gamma": 1.0, "rmse": 0.0, "defect": 0.1}],
                            mean_baseline_rmse=0.2)
    assert sel.gamma == 1.0 and sel.rows[1]["rmse_relative_degradation"] == 0.0 and sel.h7_supported


def test_unconverged_lsqr_fits_are_not_admissible():
    rows = [{"gamma": 0.0, "rmse": 0.10, "defect": 0.20, "istop": 2},
            {"gamma": 0.1, "rmse": 0.10, "defect": 0.05, "istop": 7},
            {"gamma": 1.0, "rmse": 0.10, "defect": 0.12, "istop": 1}]
    sel = core.select_gamma(rows, mean_baseline_rmse=0.15)
    assert sel.gamma == 1.0 and not sel.rows[1]["admissible"] and not sel.rows[1]["converged"]
    sel = core.select_gamma([dict(rows[0], istop=3), rows[2]], mean_baseline_rmse=0.15)
    assert sel.status == "NOT_MET" and sel.gamma is None and "GAMMA_ZERO_FIT_NOT_CONVERGED" in sel.reasons


def test_flip_diagnostic():
    targets = ["box_centroid_x", "box_centroid_y", "core_left", "core_right", "mask_box_side_left",
               "mask_box_side_right"]
    perm, mirror = core.flip_permutation(targets)
    assert perm.tolist() == [0, 1, 3, 2, 5, 4] and mirror.tolist() == [True] + [False] * 5
    b = np.array([[0.3, 0.5, 0.9, 0.1, 1.0, 0.0]])
    out = core.flip_defect(core.flip_apply(b, targets), b, targets)
    assert out["flip_defect"][0] == pytest.approx(0.0) and out["invariance_distance"][0] > 0
    with pytest.raises(ValueError):
        core.flip_permutation(["core_left"])
    assert core.laterality_agreement(["right", "none"], ["left", "none"]) == 1.0


def test_benchmark_recovers_the_equivariant_operator():
    res = core.synthetic_exact_action_benchmark(seed=11, gamma=10.0)
    assert res.defect_gamma0 > 1e-7 and res.defect_relative_to_gamma0 < 1e-6       # 1-2 px and 0.5-1 degree steps
    assert res.rmse_gamma < res.rmse_gamma0 and max(res.generator_residuals.values()) < 1e-6
    base = core.synthetic_exact_action_benchmark(seed=11, gamma=0.0)
    assert base.defect_relative_to_gamma0 == pytest.approx(1.0)
    jx, jy = core.translation_generators()
    brackets = core.lie_bracket_compatibility([jx, jy], [jx, jy])
    assert brackets[0]["structure_constants"] == pytest.approx([0.0, 0.0])
