"""Synthetic controls for the SEMTRA layer (Section 11 / 13.2); never cohort results."""
import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cxr_pilot import semtra as S  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


# ------------------------------------------------------------------ intervals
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


# ------------------------------------------------------------------ bins
def test_apply_cuts_is_exactly_right_closed():
    cuts = [0.3, 0.7]
    v = np.array([0.3, np.nextafter(0.3, np.inf), np.nextafter(0.3, -np.inf), 0.7,
                  np.nextafter(0.7, np.inf), np.nan, -1e9, 1e9])
    assert S.apply_cuts(v, cuts).tolist() == [0, 1, 0, 1, 2, -1, 0, 2]
    assert S.apply_cuts([0.5, 0.5], cuts, available=[True, False]).tolist() == [1, -1]
    assert S.apply_cuts([1.0, np.nan], []).tolist() == [0, -1]
    with pytest.raises(ValueError):
        S.apply_cuts([0.1], [0.5, 0.5])


# ------------------------------------------------------------------ WEDD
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


def test_wedd_tie_breaks_larger_min_support_then_smaller_t():
    kw = dict(min_leaf=1, max_bins=2, min_gain_bits=-1.0)  # gain filter off: all H equal
    fit10 = S.fit_discretizer(np.arange(10.0), np.zeros(10), "entropy_only_v1", **kw)
    assert fit10["cuts"] == [4.5]  # unique largest minimum child support
    fit9 = S.fit_discretizer(np.arange(9.0), np.zeros(9), "entropy_only_v1", **kw)
    assert fit9["cuts"] == [3.5]  # 3.5 and 4.5 tie on support -> smaller t
    fit_sym = S.fit_discretizer([0.0, 1.0, 2.0, 3.0], [0, 1, 1, 0], "entropy_only_v1",
                                min_leaf=1, max_bins=2)
    assert fit_sym["cuts"] == [0.5]  # equal entropy and support at 0.5 and 2.5


def test_three_quantile_comparator():
    fit = S.fit_discretizer(np.arange(300.0), None, "three_quantile_v1")
    assert fit["cuts"] == pytest.approx(np.quantile(np.arange(300.0), [1 / 3, 2 / 3]).tolist())
    dup = S.fit_discretizer(np.r_[np.zeros(240), np.arange(1.0, 61.0)], None, "three_quantile_v1")
    assert dup["cuts"] == [0.0]
    assert dup["nodes"][0]["dropped"][0]["reason"] == "duplicate"
    tiny = S.fit_discretizer(np.r_[np.zeros(295), np.arange(1.0, 6.0)], None, "three_quantile_v1")
    assert tiny["cuts"] == []  # right bin of 5 < min_leaf 10


# ------------------------------------------------------------------ stability
def test_bootstrap_recurrence_clean_cut_vs_noise():
    rng = np.random.default_rng(21)
    x = rng.uniform(0.0, 1.0, 600)
    clean = S.bootstrap_stability(x, (x > 0.5).astype(int), None, "wedd_gaussian_mm_v1", n_boot=100, seed=1)
    assert clean["recurrence"][0] >= 0.95 and clean["retained_cuts"] == clean["cuts"]
    assert clean["tolerance"] == pytest.approx(0.1 * clean["fit"]["training_iqr"])
    noise = S.bootstrap_stability(x, rng.integers(0, 2, 600), None, "wedd_gaussian_mm_v1", n_boot=100, seed=1)
    assert noise["retained_cuts"] == []
    assert all(r < 0.60 for r in noise["recurrence"])


def test_bootstrap_groups_determinism_and_parallel_equivalence():
    rng = np.random.default_rng(4)
    xg = rng.uniform(0.0, 1.0, 300)
    x = np.repeat(xg, 2) + rng.normal(0.0, 0.01, 600)
    groups = np.repeat(np.arange(300), 2)
    y = (x > 0.45).astype(int)
    a = S.bootstrap_stability(x, y, groups, "wedd_uniform_mm_v1", n_boot=40, seed=9, return_replicates=True)
    b = S.bootstrap_stability(x, y, groups, "wedd_uniform_mm_v1", n_boot=40, seed=9, return_replicates=True)
    assert a["n_groups"] == 300 and a["replicates"] == b["replicates"] and a["recurrence"] == b["recurrence"]
    pytest.importorskip("joblib")
    c = S.bootstrap_stability(x, y, groups, "wedd_uniform_mm_v1", n_boot=40, seed=9, n_jobs=2,
                              return_replicates=True)
    assert c["replicates"] == a["replicates"] and c["backend"].startswith("joblib")


def test_per_object_stability_four_of_five():
    folds = np.array([[1, 1, 1, 1, 0], [1, 1, 1, 0, 0], [1, 1, 1, 1, -1], [0, 0, 0, 0, 0]])
    stable, rate = S.per_object_stability(folds, [1, 1, 1, -1])
    assert stable.tolist() == [True, False, True, False]
    assert rate == pytest.approx(1 / 3)


# ------------------------------------------------------------------ Booleans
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


# ------------------------------------------------------------------ discovery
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
    assert len(set(r["rule_id"] for r in rules)) == len(rules)
    joint = [r["joint_n"] for r in rules]
    assert joint == sorted(joint, reverse=True)
    assert stats["n_subsets"] == 5 + 10 + 10 + 5
    again = S.discover_rules(Sx, d, NAMES5, max_rules=500)
    assert again == rules
    top = S.discover_rules(Sx, d, NAMES5, max_rules=3)
    assert top == rules[:3] or [r["rule_id"] for r in top] == [r["rule_id"] for r in rules[:3]]


def test_discover_variable_precision_under_label_noise():
    Sx, d = _planted(noise=0.03, seed=12)
    rules = S.discover_rules(Sx, d, NAMES5, max_rules=500)
    keys = [_as_key(r) for r in rules]
    for ante, cons in PLANTED:
        assert (ante, cons) in keys
        r = rules[keys.index((ante, cons))]
        assert r["tier"] == S.TIER_VARIABLE_PRECISION and r["confidence"] >= 0.9
    _check_gate_invariants(rules)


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
    rule = {"rule_id": "x", "antecedents": [(0, "f0", 1)], "consequent": 0, "joint_n": 1}
    out = S.route(np.array([[-1, 0, 0], [1, 0, 0]]), [rule])
    assert out[0]["route"] == "NO_MATCH_ABSTAIN" and out[0]["reason"] == "MATCH_MISSING_REQUIRED_SYMBOL"
    assert out[1]["route"] == "EXACT_ACCEPT"
    with pytest.raises(ValueError):
        S.route(np.array([[-1, 0, 0]]), [{"antecedents": [(0, "f0", -1)], "consequent": 1}])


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


def test_rule_id_is_content_derived_and_rough_set_diagnostic():
    a = S._rule_id([(0, "f0", 1), (2, "f2", 0)], 1)
    assert a == S._rule_id([(2, "f2", 0), (0, "f0", 1)], 1) and a != S._rule_id([(0, "f0", 1), (2, "f2", 0)], 0)
    Sx, d = _planted(n=900)
    approx = S.rough_set_approximations(Sx, d, [0, 1, 2])
    assert approx["positive_region_fraction"] == 1.0  # d is a function of f0, f1, f2
    approx2 = S.rough_set_approximations(Sx, d, [3, 4])
    assert approx2["positive_region_fraction"] < 0.2
    assert approx2["classes"][1]["boundary"] > 0


# ------------------------------------------------------------------ gate
def _gate_fixture(n_match, n_faithful, n_other=10):
    Sg = np.r_[np.ones(n_match), np.zeros(n_other)].astype(int)[:, None]
    dg = np.r_[np.ones(n_faithful), np.zeros(n_match - n_faithful), np.zeros(n_other)]
    rule = {"rule_id": "r", "antecedents": [(0, "f0", 1)], "consequent": 1, "tier": S.TIER_STRICT}
    return Sg, dg, rule


def test_gate_uses_wilson_lower_bound():
    Sg, dg, rule = _gate_fixture(30, 28)
    g = S.gate_rules([rule], Sg, dg)[0]
    assert g["eligibility"] == "ELIGIBLE" and g["validation_matched_n_patients"] == 30
    assert g["validation_faithful_n"] == 28 and round(g["validation_wilson_lower"], 2) == 0.79
    Sg, dg, rule = _gate_fixture(30, 26)
    g = S.gate_rules([rule], Sg, dg)[0]
    assert g["eligibility"] == "GATE_WILSON_LT_0.75" and round(g["validation_wilson_lower"], 2) == 0.70
    Sg, dg, rule = _gate_fixture(29, 29)
    g = S.gate_rules([rule], Sg, dg)[0]
    assert g["eligibility"] == "GATE_MATCHED_LT_30" and g["failed_gates"] == ["GATE_MATCHED_LT_30"]
    rep = S.empty_rulebook_report([g], "shared_geometry/model_fidelity")
    assert rep["status"] == "EMPTY" and rep["failures"][0]["failed_gates"] == ["GATE_MATCHED_LT_30"]


def test_gate_semantic_reference_support():
    Sg, dg, rule = _gate_fixture(30, 30)
    ok = S.gate_rules([rule], Sg, dg, S_gate_reference=Sg.copy())[0]
    assert ok["eligibility"] == "ELIGIBLE" and ok["reference_support_by_feature"][0]["agreement"] == 1.0
    sparse = Sg.copy()
    sparse[12:40, 0] = -1  # 12 of 30 matched anchors keep a reference (40 %)
    g = S.gate_rules([rule], Sg, dg, S_gate_reference=sparse)[0]
    assert g["eligibility"] == "GATE_REFERENCE_SUPPORT"
    row = g["reference_support_by_feature"][0]
    assert row["reference_n"] == 12 and row["reference_availability"] == pytest.approx(0.4)
    disagree = Sg.copy()
    disagree[:12, 0] = 0  # 18 of 30 references agree (0.60)
    g = S.gate_rules([rule], Sg, dg, S_gate_reference=disagree)[0]
    assert g["eligibility"] == "GATE_SYMBOL_AGREEMENT" and g["failed_gates"] == ["GATE_SYMBOL_AGREEMENT"]
    assert g["reference_support_by_feature"][0]["agree_n"] == 18


# ------------------------------------------------------------------ routes
def _rulebook():
    return [
        {"rule_id": "r1", "antecedents": [(0, "f0", 1)], "consequent": 1, "joint_n": 90, "tier": S.TIER_STRICT,
         "eligibility": "ELIGIBLE"},
        {"rule_id": "r2", "antecedents": [(1, "f1", 1)], "consequent": 0, "joint_n": 80,
         "tier": S.TIER_VARIABLE_PRECISION, "eligibility": "ELIGIBLE"},
        {"rule_id": "r3", "antecedents": [(2, "f2", 0), (3, "f3", 0), (4, "f4", 0), (5, "f5", 0)], "consequent": 1,
         "joint_n": 40, "tier": S.TIER_STRICT, "eligibility": "ELIGIBLE"},
        {"rule_id": "r4", "antecedents": [(2, "f2", 1), (3, "f3", 1)], "consequent": 0, "joint_n": 99,
         "tier": S.TIER_STRICT, "eligibility": "GATE_WILSON_LT_0.75"},
    ]


def test_routes_partition_and_never_emit_class_on_conflict_or_soft():
    X = np.array([
        [1, 0, 2, 2, 2, 2],    # exact r1
        [1, 1, 2, 2, 2, 2],    # conflict r1 vs r2
        [0, 0, 0, 0, 0, 2],    # soft r3 (3/4, one mismatch)
        [-1, 0, 2, 2, 2, 2],   # r1 needed an unavailable symbol
        [0, 0, 2, 2, 2, 2],    # nothing
        [1, 0, 2, 2, 2, 2],    # QC blocked
        [0, 0, 1, 1, 0, 0],    # ineligible r4 would fire; r3 has two mismatches
        [0, 0, 0, 0, 0, -1],   # soft r3 with one unavailable antecedent
    ])
    qc = np.ones(8, dtype=bool)
    qc[5] = False
    unav = np.full(X.shape, None, dtype=object)
    unav[3, 0] = "FEATURE_UNSTABLE"
    out = S.route(X, _rulebook(), qc_ok=qc, unavailable_reasons=unav)
    got = [(o["route"], o["reason"], o["accepted_consequent"]) for o in out]
    assert got == [
        ("EXACT_ACCEPT", None, 1),
        ("CONFLICT_ABSTAIN", "MATCH_CONFLICTING_CONSEQUENTS", None),
        ("SOFT_ABSTAIN", "MATCH_SOFT_ONLY", None),
        ("NO_MATCH_ABSTAIN", "MATCH_MISSING_REQUIRED_SYMBOL", None),
        ("NO_MATCH_ABSTAIN", "MATCH_NONE", None),
        ("QC_ABSTAIN", "INPUT_QC_BLOCKED", None),
        ("NO_MATCH_ABSTAIN", "MATCH_NONE", None),
        ("SOFT_ABSTAIN", "MATCH_SOFT_ONLY", None),
    ]
    assert out[0]["fired_rule_ids"] == ["r1"] and not out[0]["conflict_encounter"]
    assert out[1]["conflict_encounter"] and out[1]["fired_consequents"] == [0, 1]
    soft = out[2]["soft_candidates"][0]
    assert soft["rule_id"] == "r3" and soft["similarity"] == 0.75 and soft["n_mismatch"] == 1
    assert soft["mismatches"] == [{"feature_index": 5, "feature": "f5", "required": 0, "observed": 2,
                                   "status": "mismatch"}]
    assert out[7]["soft_candidates"][0]["mismatches"][0]["status"] == "unavailable"
    assert "FEATURE_UNSTABLE" in out[3]["reason_codes"]
    assert "r4" not in out[6]["fired_rule_ids"]
    empty = S.route(X, [_rulebook()[3]], qc_ok=qc)
    assert [o["route"] for o in empty] == ["EMPTY_RULEBOOK_ABSTAIN"] * 5 + ["QC_ABSTAIN"] + ["EMPTY_RULEBOOK_ABSTAIN"] * 2
    assert empty[0]["reason"] == "RULEBOOK_EMPTY"


def test_routes_partition_random_inputs_and_reason_route_mapping():
    rng = np.random.default_rng(13)
    X = rng.integers(-1, 3, (400, 6))
    rules = [{"rule_id": f"q{i}", "consequent": int(rng.integers(0, 2)), "joint_n": int(rng.integers(30, 99)),
              "antecedents": [(int(j), f"f{j}", int(rng.integers(0, 3)))
                              for j in sorted(rng.choice(6, size=int(rng.integers(1, 5)), replace=False))]}
             for i in range(25)]
    qc = rng.random(400) > 0.05
    out = S.route(X, rules, qc_ok=qc)
    assert len(out) == 400 and all(o["route"] in S.ROUTES for o in out)
    for o in out:
        assert (o["accepted_consequent"] is not None) == (o["route"] == "EXACT_ACCEPT")
        if o["reason"] is not None:
            assert S.REASON_CODE_ROUTE[o["reason"]] == o["route"]
        assert len(o["soft_candidates"]) <= 5
        for c in o["soft_candidates"]:
            assert c["similarity"] >= 0.75 and c["n_mismatch"] <= 1
    m = S.rule_metrics(out, rng.integers(0, 2, 400))
    assert sum(m["route_counts"].values()) == 400
    assert sum(m["route_shares"].values()) == pytest.approx(1.0)


def test_short_rules_never_soft_match():
    rule = {"rule_id": "s", "antecedents": [(0, "a", 1), (1, "b", 1)], "consequent": 1}
    out = S.route(np.array([[1, 0]]), [rule])
    assert out[0]["route"] == "NO_MATCH_ABSTAIN"  # 1/2 < 0.75


# ------------------------------------------------------------------ metrics
def test_rule_metrics_on_hand_computed_toy():
    def r(route, acc=None, fired=0, ce=False, reason=None):
        return {"route": route, "accepted_consequent": acc, "n_fired": fired, "conflict_encounter": ce,
                "reason": reason}
    routes = [
        r("EXACT_ACCEPT", 1, 1), r("EXACT_ACCEPT", 1, 1), r("EXACT_ACCEPT", 0, 1), r("EXACT_ACCEPT", 0, 2),
        r("CONFLICT_ABSTAIN", None, 2, True, "MATCH_CONFLICTING_CONSEQUENTS"),
        r("SOFT_ABSTAIN", reason="MATCH_SOFT_ONLY"), r("NO_MATCH_ABSTAIN", reason="MATCH_NONE"),
        r("NO_MATCH_ABSTAIN", reason="MATCH_MISSING_REQUIRED_SYMBOL"),
        r("QC_ABSTAIN", reason="INPUT_QC_BLOCKED"), r("NO_MATCH_ABSTAIN", reason="MATCH_NONE"),
    ]
    d = [1, 1, 1, 0, 1, 0, 0, 1, 0, 0]
    y = [1, 0, 0, np.nan, 1, 0, 1, np.nan, 0, 0]
    m = S.rule_metrics(routes, d, y_ref=y)
    assert m["N_attempted"] == 10 and m["N"] == 9
    assert m["coverage"] == pytest.approx(4 / 9) and m["abstention"] == pytest.approx(5 / 9)
    assert m["activation"] == pytest.approx(5 / 9)
    assert m["fid_cov"] == pytest.approx(3 / 4) and m["faithful_coverage"] == pytest.approx(3 / 9)
    assert m["acc_cov"] == pytest.approx(2 / 3) and m["n_accepted_y_observed"] == 3
    assert m["conflict_rate"] == pytest.approx(1 / 9) and m["conflict_encounter_rate"] == pytest.approx(1 / 9)
    assert m["soft_rate"] == pytest.approx(1 / 9)
    tax = m["audit_tax"]
    assert tax["n"] == 3 and tax["rule_reference_accuracy"] == pytest.approx(2 / 3)
    assert tax["base_reference_accuracy"] == pytest.approx(1 / 3) and tax["audit_tax"] == pytest.approx(1 / 3)
    assert tax["coverage"] == pytest.approx(4 / 9)
    assert {k: v["n"] for k, v in m["abstention_by_reason"].items()} == {
        "INPUT_QC_BLOCKED": 1, "MATCH_CONFLICTING_CONSEQUENTS": 1, "MATCH_MISSING_REQUIRED_SYMBOL": 1,
        "MATCH_NONE": 2, "MATCH_SOFT_ONLY": 1}
    assert m["per_class_coverage"][1]["n"] == 5 and m["per_class_coverage"][1]["coverage"] == pytest.approx(0.6)
    assert m["per_class_coverage"][0]["coverage"] == pytest.approx(0.25)
    assert m["route_shares"]["EXACT_ACCEPT"] == pytest.approx(0.4)
    assert sum(m["route_shares"].values()) == pytest.approx(1.0)
    assert not m["route_has_empirical_support"]["EMPTY_RULEBOOK_ABSTAIN"]
    base = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    assert S.rule_metrics(routes, d, y_ref=y, base_pred=base)["audit_tax"]["audit_tax"] == pytest.approx(2 / 3 - 2 / 3)


def test_rule_metrics_empty_policy_is_not_estimable():
    routes = [{"route": "EMPTY_RULEBOOK_ABSTAIN", "reason": "RULEBOOK_EMPTY", "n_fired": 0}] * 4
    m = S.rule_metrics(routes, [0, 1, 0, 1], y_ref=[0, 1, 1, 1])
    assert m["coverage"] == 0.0 and m["abstention"] == 1.0 and m["empty_policy"]
    assert m["fid_cov"] is None and m["acc_cov"] is None and m["audit_tax"] is None


# ------------------------------------------------------------------ registry
def test_routes_and_codes_match_registry():
    text = (REPO / "registry" / "reason_codes.yaml").read_text(encoding="utf-8")
    block = text.split("routes:")[1].split("partition_invariant")[0]
    assert set(re.findall(r"-\s+([A-Z_]+)", block)) == set(S.ROUTES)
    pairs = re.findall(r"- code: ([A-Z_]+)\s*\n\s*scope: \w+\s*\n\s*route: (\S+)", text)
    reg = {c: (None if rt == "null" else rt) for c, rt in pairs}
    assert reg == S.REASON_CODE_ROUTE
