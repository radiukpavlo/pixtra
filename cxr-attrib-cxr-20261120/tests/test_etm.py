"""Optional ETM branch acceptance tests (Section 15.2 item 12; Section 10)."""
from __future__ import annotations

import pytest
from conftest import SEED_SYNTHETIC, require_module

np = pytest.importorskip("numpy", reason="numpy required to run the ETM synthetic-control tests")


@pytest.fixture
def etm():
    return require_module("cxr_audit.etm")


def test_column_major_kronecker_identity(etm):
    rng = np.random.default_rng(SEED_SYNTHETIC)
    U = rng.normal(size=(4, 7))
    A = rng.normal(size=(9, 7))
    lhs = etm.vec(U @ A.T)
    rhs = np.kron(A, np.eye(4)) @ etm.vec(U)
    assert np.allclose(lhs, rhs)


def test_linear_operator_adjoint_identity(etm):
    rng = np.random.default_rng(SEED_SYNTHETIC + 1)
    op = etm.build_operator(A_h=rng.normal(size=(30, 6)), J_A=[rng.normal(size=(6, 6))], J_B=[rng.normal(size=(4, 4))], gamma=0.3, ridge=0.01)
    x = rng.normal(size=op.shape[1])
    y = rng.normal(size=op.shape[0])
    assert np.isclose(np.dot(op.matvec(x), y), np.dot(x, op.rmatvec(y)), rtol=1e-10)


def test_analytic_translation_and_rotation_actions(etm):
    poly = np.array([[100.0, 100.0], [200.0, 100.0], [200.0, 180.0], [100.0, 180.0]])
    b0 = etm.homogeneous_vector(poly, canvas=512)
    b_t = etm.homogeneous_vector(etm.translate(poly, dx=2, dy=0), canvas=512)
    assert np.isclose(b_t[0] - b0[0], 2 / 512) and np.isclose(b_t[2], b0[2])
    b_r = etm.homogeneous_vector(etm.rotate(poly, theta=np.deg2rad(1.0), center=(256, 256)), canvas=512)
    assert np.isclose(b_r[2], b0[2], rtol=1e-9)  # area invariant under rotation


def test_exact_action_synthetic_defect_and_fidelity_gate(etm):
    result = etm.synthetic_exact_action_benchmark(seed=SEED_SYNTHETIC, gamma=1.0)
    assert result.defect_relative_to_gamma0 < 1e-6
    assert result.rmse_relative_degradation <= 0.05  # a shrinking operator must not pass without fidelity
