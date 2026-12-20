"""Synthetic controls for the masked ridge transition (never cohort results)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cxr_pilot import transition as TR  # noqa: E402


def test_ridge_matches_sklearn_mean_loss_scaling():
    sk = pytest.importorskip("sklearn.linear_model")
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(200, 12)); y = Z @ rng.normal(size=12) + 3 + rng.normal(scale=0.1, size=200)
    for lam in (0.0, 1e-2, 1.0):
        (w, c), = TR.ridge_path(Z, y, [lam])
        ref = sk.Ridge(alpha=200 * lam, fit_intercept=True).fit(Z, y) if lam > 0 else sk.LinearRegression().fit(Z, y)
        assert np.allclose(w, ref.coef_, atol=1e-8) and np.isclose(c, ref.intercept_, atol=1e-8)


def test_pinv_equals_numpy():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(30, 50)); y = rng.normal(size=30)
    w, c = TR.pinv_fit(X, y)
    Xc = X - X.mean(0)
    ref = np.linalg.pinv(Xc, rtol=max(Xc.shape) * np.finfo(float).eps) @ (y - y.mean())
    assert np.allclose(w, ref, atol=1e-8)


def test_nested_fit_recovers_linear_targets_with_masks():
    rng = np.random.default_rng(2)
    n, k = 400, 40
    A = rng.normal(size=(n, k)) * np.linspace(0.2, 2, k)
    B = np.stack([A[:, 0] * 0.5 + 1, (A[:, 1] > 0).astype(float), rng.normal(size=n)], 1)
    M = np.ones_like(B, bool); M[::3, 0] = False
    fit = TR.fit_ridge_nested(A, B, M, np.arange(n) // 2, np.array([False, True, False]),
                              [0, 1e-4, 1e-2, 1, 10], 4, 10, 0.99, 128, "t|", A_all=A)
    pred = fit.predict(A)
    assert np.corrcoef(pred[:, 0], B[:, 0])[0, 1] > 0.99
    assert np.isfinite(fit.oof[:, 0]).all() and fit.inner_oof_all.shape == (4, n, 3)
    T, c0 = fit.operator()
    assert T.shape == (fit.prep.keep.size, 3)
    # the raw-coordinate operator reproduces the centred-form predictions in standardised units
    Z = fit.prep.transform(A)
    assert np.allclose(A[:, fit.prep.keep] @ T + c0, Z @ fit.W + fit.c, atol=1e-8)
