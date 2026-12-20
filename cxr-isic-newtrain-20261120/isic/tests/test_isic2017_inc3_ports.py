"""Synthetic controls for the increment 3 ports (transition, semtra, evaluate); no ISIC data, never study results.

Tests marked "Ported from" are the pilot synthetic controls at 6a0dbecf with the imports switched to the ISIC
package; the others are new small checks of the ported evaluate functions and the GroupBootstrap alias.
Exploratory, not pre-registered.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ISIC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ISIC))
from isic2017 import evaluate, semtra, transition

TR = transition
S = semtra
EV = evaluate


# ================================================================================================ transition
# Ported from pilot/tests/test_transition.py test_ridge_matches_sklearn_mean_loss_scaling (6a0dbecf)
def test_ridge_matches_sklearn_mean_loss_scaling():
    sk = pytest.importorskip("sklearn.linear_model")
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(200, 12)); y = Z @ rng.normal(size=12) + 3 + rng.normal(scale=0.1, size=200)
    for lam in (0.0, 1e-2, 1.0):
        (w, c), = TR.ridge_path(Z, y, [lam])
        ref = sk.Ridge(alpha=200 * lam, fit_intercept=True).fit(Z, y) if lam > 0 else sk.LinearRegression().fit(Z, y)
        assert np.allclose(w, ref.coef_, atol=1e-8) and np.isclose(c, ref.intercept_, atol=1e-8)


# Ported from pilot/tests/test_transition.py test_pinv_equals_numpy (6a0dbecf)
def test_pinv_equals_numpy():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(30, 50)); y = rng.normal(size=30)
    w, c = TR.pinv_fit(X, y)  # noqa: RUF059
    Xc = X - X.mean(0)
    ref = np.linalg.pinv(Xc, rtol=max(Xc.shape) * np.finfo(float).eps) @ (y - y.mean())
    assert np.allclose(w, ref, atol=1e-8)


# Ported from pilot/tests/test_transition.py test_nested_fit_recovers_linear_targets_with_masks (6a0dbecf)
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


# ================================================================================================ semtra
# Ported from pilot/tests/test_semtra.py test_wilson_worked_values_of_section_11_6 (6a0dbecf)
def test_wilson_worked_values_of_section_11_6():
    lo28, hi28 = S.wilson_interval(28, 30)
    lo26, _ = S.wilson_interval(26, 30)
    assert round(lo28, 2) == 0.79 and lo28 >= 0.75 and hi28 <= 1.0
    assert round(lo26, 2) == 0.70 and lo26 < 0.75
    assert all(math.isnan(v) for v in S.wilson_interval(0, 0))
    assert S.wilson_interval(0, 20)[0] == 0.0
    lo, hi = S.wilson_interval(7, 19)
    lo2, hi2 = S.wilson_interval(12, 19)
    assert lo == pytest.approx(1 - hi2) and hi == pytest.approx(1 - lo2)


# Ported from pilot/tests/test_semtra.py test_apply_cuts_is_exactly_right_closed (6a0dbecf)
def test_apply_cuts_is_exactly_right_closed():
    cuts = [0.3, 0.7]
    v = np.array([0.3, np.nextafter(0.3, np.inf), np.nextafter(0.3, -np.inf), 0.7,
                  np.nextafter(0.7, np.inf), np.nan, -1e9, 1e9])
    assert S.apply_cuts(v, cuts).tolist() == [0, 1, 0, 1, 2, -1, 0, 2]
    assert S.apply_cuts([0.5, 0.5], cuts, available=[True, False]).tolist() == [1, -1]
    assert S.apply_cuts([1.0, np.nan], []).tolist() == [0, -1]
    with pytest.raises(ValueError):
        S.apply_cuts([0.1], [0.5, 0.5])


# Ported from pilot/tests/test_semtra.py test_wedd_recovers_planted_step_at_zero_noise (6a0dbecf)
@pytest.mark.parametrize("profile", ["wedd_gaussian_mm_v1", "wedd_uniform_mm_v1", "entropy_only_v1"])
def test_wedd_recovers_planted_step_at_zero_noise(profile):
    rng = np.random.default_rng(7)
    x = rng.uniform(0.0, 1.0, 2000)
    y = (x > 0.4).astype(int)
    fit = S.fit_discretizer(x, y, profile)
    assert fit["min_leaf"] == 40 and fit["n_fit"] == 2000
    root = fit["nodes"][0]
    if profile == "wedd_uniform_mm_v1":
        # The counting-kernel density is step-like, so the density term may move the root cut
        # into a local sparse gap and a child split then refines it; both stay near the step.
        assert 1 <= len(fit["cuts"]) <= 2 and min(abs(c - 0.4) for c in fit["cuts"]) < 0.02
        assert all(abs(c - 0.4) < 0.03 for c in fit["cuts"])
        return
    assert len(fit["cuts"]) == 1 and fit["cut_paths"] == ["0"]
    assert abs(fit["cuts"][0] - 0.4) < 0.01
    assert np.mean(S.apply_cuts(x, fit["cuts"]) != y) < 0.01
    assert root["status"] == "split" and min(root["child_supports"]) >= 40
    if profile == "entropy_only_v1":  # pure split is the unique entropy minimum
        assert x[y == 0].max() <= fit["cuts"][0] < x[y == 1].min()
    else:
        assert root["bandwidth_rule"] == "robust" and root["bandwidth"] > 0


# Ported from pilot/tests/test_semtra.py test_wedd_two_planted_cuts_best_first_three_bins (6a0dbecf)
def test_wedd_two_planted_cuts_best_first_three_bins():
    rng = np.random.default_rng(3)
    x = rng.uniform(0.0, 1.0, 3000)
    y = ((x > 0.3) & (x <= 0.7)).astype(int)
    for profile in ("wedd_gaussian_mm_v1", "entropy_only_v1"):
        fit = S.fit_discretizer(x, y, profile)
        assert fit["n_bins"] == 3
        assert abs(fit["cuts"][0] - 0.3) < 0.02 and abs(fit["cuts"][1] - 0.7) < 0.02
        assert "0" in fit["cut_paths"] and set(fit["cut_paths"]) <= {"0", "0L", "0R"}
        assert all(len(nd["path"]) - 1 <= 2 for nd in fit["nodes"])
    fit2 = S.fit_discretizer(x, y, "wedd_gaussian_mm_v1", max_bins=2)
    assert len(fit2["cuts"]) == 1


# Ported from pilot/tests/test_semtra.py test_wedd_degenerate_inputs_and_exclusions (6a0dbecf)
def test_wedd_degenerate_inputs_and_exclusions():
    x = np.full(200, 0.5)
    y = np.r_[np.zeros(100), np.ones(100)]
    fit = S.fit_discretizer(x, y, "wedd_gaussian_mm_v1")
    assert fit["cuts"] == [] and fit["nodes"][0]["status"] == "leaf_constant"
    rng = np.random.default_rng(0)
    xs = rng.normal(size=300)
    pure = S.fit_discretizer(xs, np.ones(300), "wedd_gaussian_mm_v1")
    assert pure["cuts"] == [] and pure["nodes"][0]["status"] == "leaf_no_valid_candidate"
    xs_nan = xs.copy()
    xs_nan[:25] = np.nan
    fit3 = S.fit_discretizer(xs_nan, (xs > 0).astype(int), "wedd_gaussian_mm_v1")
    assert fit3["n_excluded"] == 25 and fit3["n_fit"] == 275 and fit3["min_leaf"] == 10
    with pytest.raises(ValueError):
        S.fit_discretizer(xs, np.full(300, 2), "wedd_gaussian_mm_v1")
    with pytest.raises(ValueError):
        S.fit_discretizer(xs, None, "wedd_gaussian_mm_v1")


# Ported from pilot/tests/test_semtra.py test_wedd_iqr_zero_uses_sd_fallback_and_stores_candidates (6a0dbecf)
def test_wedd_iqr_zero_uses_sd_fallback_and_stores_candidates():
    rng = np.random.default_rng(5)
    x = np.r_[np.zeros(800), rng.uniform(0.0, 1.0, 200)]
    y = (x > 0.5).astype(int)
    fit = S.fit_discretizer(x, y, "wedd_gaussian_mm_v1", store_candidates=True)
    root = fit["nodes"][0]
    assert root["iqr"] == 0.0 and root["bandwidth_rule"] == "sd_fallback_iqr_zero"
    cand = root["candidates"]
    assert cand["t"].size == root["n_candidates"]
    assert np.all(np.isnan(cand["density"][~cand["valid"]]))
    assert np.all(np.isfinite(cand["density"][cand["valid"]]))
    assert len(fit["cuts"]) >= 1 and abs(fit["cuts"][0] - 0.5) < 0.05


# Ported from pilot/tests/test_semtra.py test_wedd_tie_breaks_larger_min_support_then_smaller_t (6a0dbecf)
def test_wedd_tie_breaks_larger_min_support_then_smaller_t():
    kw = dict(min_leaf=1, max_bins=2, min_gain_bits=-1.0)  # gain filter off: all H equal  # noqa: C408
    fit10 = S.fit_discretizer(np.arange(10.0), np.zeros(10), "entropy_only_v1", **kw)
    assert fit10["cuts"] == [4.5]  # unique largest minimum child support
    fit9 = S.fit_discretizer(np.arange(9.0), np.zeros(9), "entropy_only_v1", **kw)
    assert fit9["cuts"] == [3.5]  # 3.5 and 4.5 tie on support -> smaller t
    fit_sym = S.fit_discretizer([0.0, 1.0, 2.0, 3.0], [0, 1, 1, 0], "entropy_only_v1",
                                min_leaf=1, max_bins=2)
    assert fit_sym["cuts"] == [0.5]  # equal entropy and support at 0.5 and 2.5


# Ported from pilot/tests/test_semtra.py test_three_quantile_comparator (6a0dbecf)
def test_three_quantile_comparator():
    fit = S.fit_discretizer(np.arange(300.0), None, "three_quantile_v1")
    assert fit["cuts"] == pytest.approx(np.quantile(np.arange(300.0), [1 / 3, 2 / 3]).tolist())
    dup = S.fit_discretizer(np.r_[np.zeros(240), np.arange(1.0, 61.0)], None, "three_quantile_v1")
    assert dup["cuts"] == [0.0]
    assert dup["nodes"][0]["dropped"][0]["reason"] == "duplicate"
    tiny = S.fit_discretizer(np.r_[np.zeros(295), np.arange(1.0, 6.0)], None, "three_quantile_v1")
    assert tiny["cuts"] == []  # right bin of 5 < min_leaf 10


# Ported from pilot/tests/test_semtra.py test_bootstrap_recurrence_clean_cut_vs_noise (6a0dbecf)
def test_bootstrap_recurrence_clean_cut_vs_noise():
    rng = np.random.default_rng(21)
    x = rng.uniform(0.0, 1.0, 600)
    clean = S.bootstrap_stability(x, (x > 0.5).astype(int), None, "wedd_gaussian_mm_v1", n_boot=100, seed=1)
    assert clean["recurrence"][0] >= 0.95 and clean["retained_cuts"] == clean["cuts"]
    assert clean["tolerance"] == pytest.approx(0.1 * clean["fit"]["training_iqr"])
    noise = S.bootstrap_stability(x, rng.integers(0, 2, 600), None, "wedd_gaussian_mm_v1", n_boot=100, seed=1)
    assert noise["retained_cuts"] == []
    assert all(r < 0.60 for r in noise["recurrence"])


# Ported from pilot/tests/test_semtra.py test_bootstrap_groups_determinism_and_parallel_equivalence (6a0dbecf),
# serial part only: the joblib n_jobs=2 equivalence check is not ported (single-process rule on this host).
def test_bootstrap_groups_determinism_serial():
    rng = np.random.default_rng(4)
    xg = rng.uniform(0.0, 1.0, 300)
    x = np.repeat(xg, 2) + rng.normal(0.0, 0.01, 600)
    groups = np.repeat(np.arange(300), 2)
    y = (x > 0.45).astype(int)
    a = S.bootstrap_stability(x, y, groups, "wedd_uniform_mm_v1", n_boot=40, seed=9, return_replicates=True)
    b = S.bootstrap_stability(x, y, groups, "wedd_uniform_mm_v1", n_boot=40, seed=9, return_replicates=True)
    assert a["n_groups"] == 300 and a["replicates"] == b["replicates"] and a["recurrence"] == b["recurrence"]
    assert a["backend"] == "serial"


# Ported from pilot/tests/test_semtra.py test_boolean_threshold_youden_and_central_band (6a0dbecf)
def test_boolean_threshold_youden_and_central_band():
    p = np.linspace(0.0, 1.0, 101)
    ref = (p >= 0.6).astype(int)
    theta, delta, det = S.fit_boolean_thresholds(p, ref, return_details=True)
    assert theta == pytest.approx(0.6) and det["youden_j"] == pytest.approx(1.0)
    assert delta == pytest.approx(0.105)
    st = S.boolean_states(p, theta, delta)
    assert int((st == -1).sum()) == 21 == det["k_band"]  # ceil(0.2 * 101) scores nearest theta
    assert np.all(st[p >= 0.705] == 1) and np.all(st[p <= 0.495] == 0)
    assert S.boolean_states([np.nan, 0.9, 0.1], 0.5, 0.1).tolist() == [-1, 1, 0]
    assert S.boolean_states([0.5], 0.5, 0.0).tolist() == [1]
    with pytest.raises(ValueError):
        S.fit_boolean_thresholds([0.1, 0.2], [1, 1])


# Ported from pilot/tests/test_semtra.py _planted, PLANTED, NAMES5, _as_key, _check_gate_invariants (6a0dbecf)
def _planted(n=3000, noise=0.0, seed=11):
    rng = np.random.default_rng(seed)
    Sx = rng.integers(0, 3, (n, 5))
    d = np.zeros(n, dtype=int)
    d[(Sx[:, 0] == 0) & (Sx[:, 1] == 0)] = 1
    d[(Sx[:, 0] == 1) & (Sx[:, 2] == 2)] = 1
    if noise:
        flip = rng.random(n) < noise
        d[flip] = 1 - d[flip]
    return Sx, d


PLANTED = [({(0, 0), (1, 0)}, 1), ({(0, 1), (2, 2)}, 1), ({(0, 2)}, 0)]
NAMES5 = [f"f{j}" for j in range(5)]


def _as_key(rule):
    return {(j, v) for j, _, v in rule["antecedents"]}, rule["consequent"]


def _check_gate_invariants(rules, min_antecedent=30, min_conf=0.9, max_len=4):
    for r in rules:
        assert r["antecedent_n"] >= min_antecedent and r["confidence"] >= min_conf and r["length"] <= max_len
        assert r["confidence"] == pytest.approx(r["joint_n"] / r["antecedent_n"])
        assert all(v >= 0 for _, _, v in r["antecedents"])


# Ported from pilot/tests/test_semtra.py test_discover_recovers_planted_rules_zero_noise (6a0dbecf)
def test_discover_recovers_planted_rules_zero_noise():
    Sx, d = _planted()
    rules, stats = S.discover_rules(Sx, d, NAMES5, max_rules=500, return_stats=True)
    keys = [_as_key(r) for r in rules]
    for ante, cons in PLANTED:
        assert (ante, cons) in keys
        r = rules[keys.index((ante, cons))]
        assert r["tier"] == S.TIER_STRICT and r["confidence"] == 1.0
    _check_gate_invariants(rules)
    for a, ca in keys:  # no strict superset of a same-consequent rule survives
        assert not any(b < a and cb == ca for b, cb in keys)
    assert len(set(r["rule_id"] for r in rules)) == len(rules)  # noqa: C401
    joint = [r["joint_n"] for r in rules]
    assert joint == sorted(joint, reverse=True)
    assert stats["n_subsets"] == 5 + 10 + 10 + 5
    again = S.discover_rules(Sx, d, NAMES5, max_rules=500)
    assert again == rules
    top = S.discover_rules(Sx, d, NAMES5, max_rules=3)
    assert top == rules[:3] or [r["rule_id"] for r in top] == [r["rule_id"] for r in rules[:3]]


# Ported from pilot/tests/test_semtra.py test_discover_variable_precision_under_label_noise (6a0dbecf)
def test_discover_variable_precision_under_label_noise():
    Sx, d = _planted(noise=0.03, seed=12)
    rules = S.discover_rules(Sx, d, NAMES5, max_rules=500)
    keys = [_as_key(r) for r in rules]
    for ante, cons in PLANTED:
        assert (ante, cons) in keys
        r = rules[keys.index((ante, cons))]
        assert r["tier"] == S.TIER_VARIABLE_PRECISION and r["confidence"] >= 0.9
    _check_gate_invariants(rules)


# Ported from pilot/tests/test_semtra.py test_unavailable_symbol_never_acts_as_literal (6a0dbecf), discovery part
# only: the route() assertions are not ported (route is not part of the ISIC port).
def test_unavailable_symbol_never_acts_as_literal():
    rng = np.random.default_rng(2)
    n = 1500
    d = rng.integers(0, 2, n)
    Sx = rng.integers(0, 3, (n, 3))
    Sx[d == 1, 0] = -1  # missingness perfectly predicts the class
    rules, stats = S.discover_rules(Sx, d, ["f0", "f1", "f2"], return_stats=True)
    assert all(v >= 0 for r in rules for _, _, v in r["antecedents"])
    assert stats["excluded_by_subset"][(0,)] == int((d == 1).sum())
    assert not any(r["consequent"] == 1 for r in rules)


# Ported from pilot/tests/test_semtra.py test_backward_deletion_removes_irrelevant_antecedent (6a0dbecf)
def test_backward_deletion_removes_irrelevant_antecedent():
    rng = np.random.default_rng(8)
    n = 2000
    Sx = np.c_[rng.integers(0, 2, n), rng.integers(0, 3, n), rng.integers(0, 3, n)]
    d = Sx[:, 0].copy()
    rules, stats = S.discover_rules(Sx, d, ["f0", "noise1", "noise2"], return_stats=True)
    assert stats["n_admitted_granules"] > 2  # larger subsets were admitted, then reduced
    assert sorted((tuple(r["antecedents"]), r["consequent"]) for r in rules) == [
        (((0, "f0", 0),), 0), (((0, "f0", 1),), 1)]
    assert all(r["origin_subset"] == [0] for r in rules)


# Ported from pilot/tests/test_semtra.py test_groups_count_patients_not_rows (6a0dbecf)
def test_groups_count_patients_not_rows():
    Sx, d = _planted(n=1200)
    Sd = np.repeat(Sx, 2, axis=0)
    dd = np.repeat(d, 2)
    groups = np.repeat(np.arange(1200), 2)
    grouped = S.discover_rules(Sd, dd, NAMES5, groups=groups, max_rules=500)
    plain = S.discover_rules(Sx, d, NAMES5, max_rules=500)
    assert [r["rule_id"] for r in grouped] == [r["rule_id"] for r in plain]
    for g, p in zip(grouped, plain):
        assert g["antecedent_n"] == p["antecedent_n"] and g["n_objects_matched"] == 2 * p["antecedent_n"]
        assert g["count_unit"] == "group"


# Ported from pilot/tests/test_semtra.py test_rule_id_is_content_derived_and_rough_set_diagnostic (6a0dbecf),
# rule_id part only: rough_set_approximations is not part of the ISIC port.
def test_rule_id_is_content_derived():
    a = S._rule_id([(0, "f0", 1), (2, "f2", 0)], 1)
    assert a == S._rule_id([(2, "f2", 0), (0, "f0", 1)], 1) and a != S._rule_id([(0, "f0", 1), (2, "f2", 0)], 0)


# ================================================================================================ evaluate (new)
def test_auroc_hand_values_ties_and_one_class():
    assert EV.auroc(np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.35, 0.8])) == pytest.approx(0.75)
    assert EV.auroc(np.array([0, 1]), np.array([0.5, 0.5])) == pytest.approx(0.5)  # a tie counts one half
    assert math.isnan(EV.auroc(np.array([1, 1]), np.array([0.2, 0.3])))


def test_average_precision_hand_value_and_no_positive():
    assert EV.average_precision(np.array([1, 0, 1]), np.array([0.9, 0.8, 0.7])) == pytest.approx((1 + 2 / 3) / 2)
    assert math.isnan(EV.average_precision(np.array([0, 0]), np.array([0.2, 0.3])))


def test_ece_equal_mass_hand_value_and_empty_bins():
    p = np.array([0.1, 0.1, 0.9, 0.9])
    y = np.array([0, 0, 1, 1])
    e, counts = EV.ece_equal_mass(y, p, bins=2)
    assert e == pytest.approx(0.1) and counts == [2, 2]
    e5, counts5 = EV.ece_equal_mass(y, p, bins=5)
    assert counts5 == [1, 1, 1, 1, 0] and e5 == pytest.approx(0.1)


def test_calibration_slope_intercept_near_identity_when_calibrated():
    rng = np.random.default_rng(3)
    z = rng.normal(0.0, 1.5, 20000)
    p = 1.0 / (1.0 + np.exp(-z))
    y = (rng.random(z.size) < p).astype(float)
    intercept, slope = EV.calibration_slope_intercept(y, p)
    assert abs(intercept) < 0.1 and abs(slope - 1.0) < 0.1
    _, slope_over = EV.calibration_slope_intercept(y, 1.0 / (1.0 + np.exp(-2.0 * z)))
    assert slope_over == pytest.approx(0.5, abs=0.1)  # overconfident scores give a slope below one


def test_cluster_bootstrap_means_rows_ci_and_boot_stat():
    groups = np.array(["a", "a", "b", "c"])
    values = np.array([1.0, 3.0, 5.0, 7.0])
    rows = np.ones(4, dtype=bool)
    bs = EV.PatientBootstrap(groups, 200, 7)
    assert bs.counts.shape == (200, 3) and np.all(bs.counts.sum(axis=1) == 3)
    assert np.array_equal(bs.counts, EV.PatientBootstrap(groups, 200, 7).counts)
    have, pm = bs.patient_means(values, rows)
    assert have.tolist() == [0, 1, 2] and pm.tolist() == [2.0, 5.0, 7.0]
    point, reps = bs.pw_mean(values, rows)
    assert point == pytest.approx(14 / 3)
    assert np.allclose(reps, bs.counts @ pm / 3)
    idx = bs.rows_for(0, rows)
    assert len(idx) == int(bs.counts[0, bs.inv].sum())
    st = EV.boot_stat(bs, rows, lambda i: values[i].mean())
    assert st.shape == (200,) and st[0] == pytest.approx(values[idx].mean())
    assert EV.boot_stat(bs, rows, lambda i: values[i].mean(), n_boot=5).shape == (5,)

    def boom(_):
        raise RuntimeError("synthetic")

    assert np.all(np.isnan(EV.boot_stat(bs, rows, boom, n_boot=3)))


def test_ci_quantiles_and_not_estimable():
    reps = np.arange(1000.0)
    lo, hi, n = EV.ci(reps)
    assert (lo, hi, n) == (pytest.approx(np.quantile(reps, 0.025)), pytest.approx(np.quantile(reps, 0.975)), 1000)
    few_nan = reps.copy()
    few_nan[:40] = np.nan  # 4 % invalid: still estimable
    assert EV.ci(few_nan)[2] == 960 and np.isfinite(EV.ci(few_nan)[0])
    many_nan = reps.copy()
    many_nan[:60] = np.nan  # 6 % invalid: NE
    lo_ne, hi_ne, n_ne = EV.ci(many_nan)
    assert math.isnan(lo_ne) and math.isnan(hi_ne) and n_ne == 940


def test_group_bootstrap_is_the_pilot_class():
    assert EV.GroupBootstrap is EV.PatientBootstrap
    g = EV.GroupBootstrap(np.array([10, 10, 11]), 4, 1)
    assert np.array_equal(g.counts, EV.PatientBootstrap(np.array([10, 10, 11]), 4, 1).counts)
