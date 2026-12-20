"""Baselines on the rulebook's predicates (§11.11), rule-set Jaccard and the cross-validated certification scoring
(§11.7), and the decision-span bootstrap helpers (§13.5.3). Synthetic toy data only.
"""
from __future__ import annotations

import pytest
from conftest import require_module

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pr = require_module("cxr_audit.semtra.production_rules")
bl = require_module("cxr_audit.semtra.baselines")
ds = require_module("cxr_audit.audits.decision_span")

P, R = pr.Predicate, pr.Rule


def toy():
    """x in (0, 1]: positive above 0.5 except 10 % noise; a three-level state s unrelated to y."""

    rng = np.random.default_rng(7)
    x = rng.uniform(0, 1, 200)
    y = (x > 0.5).astype(int)
    flip = rng.choice(200, 20, replace=False)
    y[flip] = 1 - y[flip]
    s = np.array(["absent", "uncertain", "present"], dtype=object)[rng.integers(0, 3, 200)]
    attributes = {"x": (P("x", "<=", 0.5), P("x", ">", 0.5)),
                  "s": tuple(P("s", "==", level) for level in ("absent", "uncertain", "present"))}
    return pd.DataFrame({"x": x, "s": s}), y, attributes


def test_cart_splits_on_the_informative_predicate_with_leaf_limits():
    data, y, attributes = toy()
    cart = bl.fit_cart(data, y, attributes, max_leaves=12, min_samples_leaf=20)
    assert cart.status == "OK" and 2 <= len(cart.leaves) <= 12
    assert cart.leaves[0].literals[0][0].name == "x <= 0.5"           # root split: the first informative predicate
    fired = bl.decide(cart, data)
    assert all(int((fired == i).sum()) >= 20 for i in range(len(cart.leaves)))
    again = bl.fit_cart(data, y, attributes, max_leaves=12, min_samples_leaf=20)
    assert again.to_dict() == cart.to_dict()                           # deterministic
    assert bl.Baseline.from_dict(cart.to_dict()).to_dict() == cart.to_dict()


def test_cart_respects_the_leaf_cap_and_unavailable_values_go_false():
    data, y, attributes = toy()
    assert len(bl.fit_cart(data, y, attributes, max_leaves=2, min_samples_leaf=20).leaves) == 2
    data.loc[:9, "x"] = np.nan
    cart = bl.fit_cart(data, y, attributes, max_leaves=2, min_samples_leaf=20)
    fired = bl.decide(cart, data)
    assert set(fired[:10].tolist()) == {1}                             # NaN fails "x <= 0.5": the false branch


def test_one_r_picks_the_most_accurate_attribute_and_majority_ties_to_negative():
    data, y, attributes = toy()
    one_r = bl.fit_one_r(data, y, attributes)
    assert one_r.metadata["attribute"] == "x" and one_r.metadata["discovery_accuracy"] == pytest.approx(0.9)
    assert [leaf.consequent for leaf in one_r.leaves[:2]] == [0, 1] and one_r.leaves[-1].literals == ()
    assert bl.fit_one_r(data, y, {}).status == "NE"
    tie = bl.fit_majority(data.iloc[:2], np.array([0, 1]))
    assert tie.leaves[0].consequent == 0


def test_baseline_tiers_use_first_fire_counts():
    data, y, attributes = toy()
    one_r = bl.certify(bl.fit_one_r(data, y, attributes), data, y)
    records = one_r.certification
    assert sum(r["matched"] for r in records) == len(y)
    assert {r["tier"] for r in records} <= set(pr.TIERS)
    assert records[0]["tier"] == "CERTIFIED"                            # ~100 rows at 90 % precision


def test_rule_set_jaccard_exact_and_relaxed():
    a = [R((P("x", "<=", 0.5),), 0, "L1"), R((P("s", "==", "present"),), 1, "L2")]
    b = [R((P("x", "<=", 0.4),), 0, "L1"), R((P("s", "==", "present"),), 1, "L2"), R((P("x", ">", 0.9),), 1, "L3")]
    assert pr.rule_set_jaccard(a, b) == pytest.approx(1 / 4)
    assert pr.rule_set_jaccard(a, b, relaxed=True) == pytest.approx(2 / 3)
    assert not pr.relaxed_match(a[0], R((P("x", ">", 0.5),), 0, "L1"))  # (-inf, 0.5] and (0.5, inf) do not overlap
    assert np.isnan(pr.rule_set_jaccard([], []))


def test_cross_validated_scoring_pools_held_out_folds():
    data, y, _ = toy()
    rule = R((P("x", ">", 0.5),), 1, "L1")
    policy = pr.RulePolicy()
    final = pr.learn_rulebook([rule], data, y, head="toy", exclusions=(), policy=policy)
    folds = np.arange(len(y)) % 5
    books = {j: final for j in range(5)}
    frames = {j: data[folds == j].reset_index(drop=True) for j in range(5)}
    ys = {j: y[folds == j] for j in range(5)}
    cv = pr.cross_validated_certification(final, books, frames, ys)
    assert cv["status"] == "OK" and cv["n_held_out"] == len(y) and cv["fidelity"] == pytest.approx(0.9)
    assert cv["rules"][0]["recurrence"] == 5 and cv["rules"][0]["matched"] == int((data["x"] > 0.5).sum())
    assert cv["stability"]["pairwise_folds"]["exact"] == 1.0 and cv["stability"]["folds_vs_final"]["pairs"] == 5
    assert sum(g["cases"] for g in cv["by_ladder_level"].values()) == len(y)


def test_weighted_r2_matches_held_out_r2_with_unit_weights():
    rng = np.random.default_rng(3)
    A_fit, A_eval = rng.normal(size=(80, 6)), rng.normal(size=(40, 6))
    w = rng.normal(size=6)
    l_fit, l_eval = A_fit @ w + rng.normal(size=80), A_eval @ w + rng.normal(size=40)
    D = np.eye(6)[:, :3]
    yhat = ds.span_predictions(A_fit, l_fit, A_eval, D)
    assert ds.weighted_r2(l_eval, yhat) == pytest.approx(ds.span_r2(A_fit, l_fit, A_eval, l_eval, D))
    assert np.isnan(ds.weighted_r2(np.ones(4), np.zeros(4)))
