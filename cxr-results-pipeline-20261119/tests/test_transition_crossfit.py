"""Full-train and cross-fitted transitions (SPECIFICATION.md §9.3, E26; Section 15.2): synthetic algorithm controls."""
from __future__ import annotations

import pytest
from conftest import SEED_SYNTHETIC, require_module

np = pytest.importorskip("numpy", reason="numpy required for the transition synthetic controls")


@pytest.fixture
def ridge():
    return require_module("cxr_audit.transition.ridge")


def _fixture(seed, n_pat=120, k=10, l=3):
    rng = np.random.default_rng(seed)
    per = rng.integers(1, 3, size=n_pat)                     # one or two studies per patient
    groups = np.repeat(np.arange(n_pat), per)
    n = groups.size
    folds = (np.arange(n_pat) % 5)[groups]                   # patient-grouped outer folds
    T = rng.normal(size=(k, l))
    A_full = rng.normal(size=(n, k))
    A_cf = {f: A_full + 0.01 * rng.normal(size=(n, k)) for f in range(5)}
    B = A_full @ T + rng.normal(size=l)
    M = rng.random((n, l)) > 0.2
    return A_full, A_cf, B, M, groups, folds


def test_every_train_row_gets_exactly_one_out_of_fold_reconstruction(ridge):
    A_full, A_cf, B, M, groups, folds = _fixture(SEED_SYNTHETIC)
    ts = ridge.fit_transitions(A_full, A_cf, B, M, groups, folds, ["fraction"] * 3)
    assert np.isfinite(ts.bhat_cf).all() and ts.bhat_cf.shape == B.shape
    assert sorted(ts.crossfit) == [0, 1, 2, 3, 4]
    # near-noiseless linear data: out-of-fold reconstructions recover B
    assert np.max(np.abs(ts.bhat_cf - B)) < 0.5


def test_no_crossfitted_transition_sees_its_own_fold(ridge):
    A_full, A_cf, B, M, groups, folds = _fixture(SEED_SYNTHETIC + 1)
    ts = ridge.fit_transitions(A_full, A_cf, B, M, groups, folds, ["fraction"] * 3)
    B2 = B.copy()
    B2[folds == 2] += 100.0                                  # corrupt only fold 2's references
    ts2 = ridge.fit_transitions(A_full, A_cf, B2, M, groups, folds, ["fraction"] * 3)
    assert np.allclose(ts.bhat_cf[folds == 2], ts2.bhat_cf[folds == 2])
    assert np.allclose(np.nan_to_num(ts.crossfit[2].W), np.nan_to_num(ts2.crossfit[2].W))


def test_patient_spanning_folds_is_rejected(ridge):
    A_full, A_cf, B, M, groups, folds = _fixture(SEED_SYNTHETIC + 2)
    bad = folds.copy()
    two = np.flatnonzero(np.bincount(groups) == 2)[0]
    bad[np.flatnonzero(groups == two)[0]] = (bad[np.flatnonzero(groups == two)[0]] + 1) % 5
    with pytest.raises(ValueError, match="spans outer folds"):
        ridge.fit_transitions(A_full, A_cf, B, M, groups, bad, ["fraction"] * 3)


def test_raw_operator_matches_the_centered_form_once(ridge):
    A_full, _, B, M, groups, _ = _fixture(SEED_SYNTHETIC + 3)
    t = ridge.fit_transition(A_full, B, M, groups, ["fraction"] * 3)
    T, b = t.raw_operator()
    assert np.allclose(A_full @ T + b, t.standardized_scores(A_full), atol=1e-9)


def test_constant_and_sparse_targets_are_excluded_with_reasons(ridge):
    A_full, _, B, M, groups, _ = _fixture(SEED_SYNTHETIC + 4)
    B = B.copy()
    M = M.copy()
    B[:, 1] = 0.25
    M[:, 2] = False
    M[:9, 2] = True
    t = ridge.fit_transition(A_full, B, M, groups, ["fraction"] * 3)
    assert t.excluded_targets == {1: "constant_target_descriptive", 2: "fewer_than_10_observed_rows"}
    assert np.isnan(t.predict_scores(A_full)[:, 1:]).all()


def test_inner_folds_are_patient_grouped_and_deterministic(ridge):
    groups = np.repeat(np.arange(40), 2)
    a = ridge.inner_fold_labels(groups, 4, "s")
    assert (a == ridge.inner_fold_labels(groups, 4, "s")).all()
    assert all(np.unique(a[groups == g]).size == 1 for g in range(40))
    assert sorted(np.unique(a).tolist()) == [0, 1, 2, 3]


def test_lambda_ties_go_to_the_larger_value(ridge):
    assert ridge._largest_argmin(np.array([0.3, 0.1, 0.1, np.nan, 0.2])) == 2


def test_ensemble_averages_scores_not_latents(ridge):
    A_full, A_cf, B, M, groups, folds = _fixture(SEED_SYNTHETIC + 5)
    ts = ridge.fit_transitions(A_full, A_cf, B, M, groups, folds, ["fraction"] * 3)
    rows = {k: A_cf[k][:7] for k in A_cf}
    ens = ridge.ensemble_scores(ts.crossfit, rows)
    manual = np.mean([ts.crossfit[k].predict_scores(rows[k]) for k in sorted(rows)], axis=0)
    assert np.allclose(ens, manual)
