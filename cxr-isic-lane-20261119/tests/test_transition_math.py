"""Affine recovery, SVD ridge equivalence and typed transforms (Section 15.2 items 1-2; Section 9)."""
from __future__ import annotations

import pytest
from conftest import SEED_SYNTHETIC, require_module

np = pytest.importorskip("numpy", reason="numpy required to run the transition-math synthetic-control tests")


@pytest.fixture
def transition():
    return require_module("cxr_audit.transition.ridge")


def test_affine_recovery_with_masks(transition):
    rng = np.random.default_rng(SEED_SYNTHETIC)
    n, k, l = 400, 12, 5
    A = rng.normal(size=(n, k))
    T_true = rng.normal(size=(k, l))
    b_true = rng.normal(size=l)
    B = A @ T_true + b_true
    M = rng.random((n, l)) > 0.3  # per-target masks retaining full rank
    fit = transition.fit_masked_ridge(A, B, M, lam=0.0)
    B_hat = transition.predict(fit, A)
    rel = np.linalg.norm((B_hat - B)[M]) / np.linalg.norm(B[M])
    assert rel < 1e-10
    # the intercept must not drift because of global versus observed-subset centering
    assert np.allclose(fit.intercept_raw, b_true, atol=1e-8)


def test_svd_ridge_matches_reference_solver(transition):
    rng = np.random.default_rng(SEED_SYNTHETIC + 1)
    n, r = 300, 20
    Z = rng.normal(size=(n, r))
    y = Z @ rng.normal(size=r) + 0.1 * rng.normal(size=n)
    lam = 0.5
    w_svd, c_svd = transition.ridge_svd(Z, y, lam)
    Zc = Z - Z.mean(0)
    yc = y - y.mean()
    # mean-loss convention: penalty enters as n * lam on the normal equations
    w_ref = np.linalg.solve(Zc.T @ Zc + n * lam * np.eye(r), Zc.T @ yc)
    c_ref = y.mean() - Z.mean(0) @ w_ref
    assert np.allclose(w_svd, w_ref, rtol=1e-8, atol=1e-10)
    assert np.isclose(c_svd, c_ref, rtol=1e-8)


def test_pseudoinverse_baseline_matches_numpy(transition):
    rng = np.random.default_rng(SEED_SYNTHETIC + 2)
    A = rng.normal(size=(50, 8))
    B = rng.normal(size=(50, 3))
    T_hist = transition.pseudoinverse_transition(A, B)
    assert np.allclose(T_hist, np.linalg.pinv(A - A.mean(0)) @ (B - B.mean(0)), atol=1e-10)


def test_typed_transforms_round_trip():
    tt = require_module("cxr_audit.transition.transforms")
    x = np.array([0.0, 0.2, 0.9, 1.0])
    for name in ("identity", "logit_clipped"):
        g = tt.get(name)
        assert np.allclose(g.inverse(g.forward(x)), np.clip(x, 0.001, 0.999) if name == "logit_clipped" else x)
    counts = np.array([0.0, 1.0, 7.0])
    g = tt.get("log1p")
    assert np.allclose(g.inverse(g.forward(counts)), counts)
    assert g.inverse(np.array([-5.0]))[0] == 0.0  # zero floor


def test_targets_with_fewer_than_ten_rows_are_excluded(transition):
    rng = np.random.default_rng(SEED_SYNTHETIC + 3)
    A = rng.normal(size=(60, 6))
    B = rng.normal(size=(60, 2))
    M = np.ones((60, 2), dtype=bool)
    M[9:, 1] = False  # only 9 observed rows for target 1
    fit = transition.fit_masked_ridge(A, B, M, lam=0.0)
    assert fit.excluded_targets == {1: "fewer_than_10_observed_rows"}
