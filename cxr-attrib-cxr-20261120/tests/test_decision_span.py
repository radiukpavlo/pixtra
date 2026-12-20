"""Decision-span audit core on synthetic data (ADR-0004 decision 9). An algorithm control, not cohort evidence."""
from __future__ import annotations

import pytest
from conftest import SEED_SYNTHETIC, require_module

np = pytest.importorskip("numpy")
span = require_module("cxr_audit.audits.decision_span")


@pytest.fixture(scope="module")
def synthetic():
    rng = np.random.default_rng(SEED_SYNTHETIC)
    k, l, n_fit, n_eval = 40, 5, 400, 200
    A = rng.normal(size=(n_fit + n_eval, k))
    T = rng.normal(size=(k, l))
    q, _ = np.linalg.qr(T)
    w_in = T @ rng.normal(size=l)
    w_out = rng.normal(size=k)
    w_out -= q @ (q.T @ w_out)                    # orthogonal to span(T)
    logit_in = A @ w_in + 0.05 * rng.normal(size=len(A))
    logit_out = A @ w_out + 0.05 * rng.normal(size=len(A))
    return A[:n_fit], A[n_fit:], T, logit_in, logit_out, n_fit


def test_held_out_r2_matches_hand_computation():
    rng = np.random.default_rng(SEED_SYNTHETIC + 1)
    F = rng.normal(size=(50, 2))
    y = 1.0 + F @ np.array([2.0, -1.0])
    assert span.held_out_r2(F[:30], y[:30], F[30:], y[30:]) == pytest.approx(1.0, abs=1e-12)
    flat = np.zeros((20, 1))
    yr = rng.normal(size=20)
    expected = 1 - ((yr[10:] - yr[:10].mean()) ** 2).sum() / ((yr[10:] - yr[10:].mean()) ** 2).sum()
    assert span.held_out_r2(flat[:10], yr[:10], flat[10:], yr[10:]) == pytest.approx(expected)


def test_direction_inside_the_span_beats_the_random_subspace_null(synthetic):
    A_fit, A_eval, T, logit_in, _, n = synthetic
    res = span.decision_span_audit(A_fit, logit_in[:n], A_eval, logit_in[n:], T, n_subspaces=200, seed=7)
    assert res.dim == 5 and not res.full_span
    assert res.r2 > 0.99 and res.null_q95 < 0.6
    assert res.p_value == pytest.approx(1 / 201)


def test_direction_orthogonal_to_the_span_is_not_explained(synthetic):
    A_fit, A_eval, T, _, logit_out, n = synthetic
    res = span.decision_span_audit(A_fit, logit_out[:n], A_eval, logit_out[n:], T, n_subspaces=200, seed=7)
    assert res.r2 < 0.05 and res.p_value > 0.05


def test_null_is_reproducible(synthetic):
    A_fit, A_eval, _, logit_in, _, n = synthetic
    a = span.random_subspace_null(A_fit, logit_in[:n], A_eval, logit_in[n:], 5, 20, seed=3)
    b = span.random_subspace_null(A_fit, logit_in[:n], A_eval, logit_in[n:], 5, 20, seed=3)
    assert np.array_equal(a, b)
    with pytest.raises(ValueError):
        span.random_subspace_null(A_fit, logit_in[:n], A_eval, logit_in[n:], 41, 2, seed=3)
