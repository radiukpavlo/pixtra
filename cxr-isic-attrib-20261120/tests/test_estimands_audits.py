"""S17 estimands (§3.3), rulebook adequacy (D36), decision-span additions (§13.5.3) and controls (§13.5.5) on
synthetic arrays only."""

from __future__ import annotations

import numpy as np
import pytest
import yaml

from cxr_audit.audits import controls, decision_span
from cxr_audit.eval import estimands as es
from cxr_audit.eval.bootstrap import make_draws

R = 300
TARGETS = [t for ts in es.PRIMARY_FAMILIES.values() for t in ts]


def _cell(rng, patients, draws, noise, drop=()):
    n = patients.size
    out = {}
    for t in TARGETS:
        if t in drop:
            continue
        y = rng.uniform(0, 1, n) * (rng.uniform(size=n) < 0.3)
        yhat = y + rng.normal(scale=noise, size=n)
        out[t] = es.target_errors(t, y, yhat, np.ones(n, bool), float(y.mean()), float(y.std()), patients, draws)
    return out


def test_an_ne_interval_withdraws_rho_and_the_estimand9_p_value():
    # three bootstrap patients; one patient observed for one union and one band target (review 2026-10-18)
    from cxr_audit.eval.multiplicity import benjamini_hochberg

    patients = np.array([0, 1, 2])
    draws = make_draws(patients, 2000, 20260906)
    obs = np.array([True, False, False])
    y, ybar = np.zeros(3), 1.0
    errs = {t: es.target_errors(t, y, y + 0.2, obs, ybar, 1.0, patients, draws)
            for t in ("box_union_fraction", "box_band_top_fraction")}
    out = es.co_primary(errs, errs, draws)
    assert out.rho_grid.interval.status == "NE" and out.rho_grid.status == "NE"
    assert 0 < out.rho_grid.interval.n_valid < 0.95 * draws.replicates
    assert out.estimand9["status"] == "NE" and np.isnan(out.estimand9["p_value"])
    assert out.estimand9["interval_excludes_zero"] is False and out.sequence.h1_accepted is False
    bh = benjamini_hochberg([0.001, 0.002, 0.003, 0.004, out.estimand9["p_value"]])
    assert list(bh.rejected) == [True, True, True, True, False]       # BH never rejects the NE member


def test_rho_weights_families_equally_and_matches_a_hand_computation():
    rng = np.random.default_rng(0)
    patients = np.repeat(np.arange(80), 2)
    draws = make_draws(patients, R, 20260906)
    errs = _cell(rng, patients, draws, 0.05)
    res = es.primary_rho(errs, draws)
    def pm(e, codes):
        return np.array([np.abs(e[codes == p]).mean() for p in range(80)])

    hand = {t: 1 - pm(te.err_model, te.codes).mean() / pm(te.err_mean, te.codes).mean() for t, te in errs.items()}
    fam = {f: np.mean([hand[t] for t in ts]) for f, ts in es.PRIMARY_FAMILIES.items()}
    assert res.interval.estimate == pytest.approx(np.mean(list(fam.values())))
    assert res.per_family == pytest.approx(fam) and res.lower <= res.interval.estimate <= res.interval.upper
    rmse = es.primary_rho(errs, draws, loss="rmse")
    assert rmse.status == "ok" and rmse.interval.estimate != res.interval.estimate


def test_aggregate_is_withdrawn_with_fewer_than_two_families():
    rng = np.random.default_rng(1)
    patients = np.arange(60)
    draws = make_draws(patients, R, 20260906)
    errs = _cell(rng, patients, draws, 0.05, drop=TARGETS[1:])
    res = es.primary_rho(errs, draws)
    assert res.status == "NE" and res.interval.status == "NE" and np.isnan(res.lower)


def test_co_primary_sequence_and_estimand_9_share_one_draw():
    rng = np.random.default_rng(2)
    patients = np.repeat(np.arange(150), 2)
    draws = make_draws(patients, R, 20260906)
    grid = _cell(rng, patients, draws, 0.02)
    gap = _cell(np.random.default_rng(2), patients, draws, 0.2, drop=("box_centroid_x",))
    out = es.co_primary(grid, gap, draws)
    assert out.sequence.h1_accepted and out.sequence.h2_tested
    assert out.delta_rho.families["centroid"] == ("box_centroid_y",)       # paired on targets estimable in both
    assert out.estimand9["interval_excludes_zero"] and out.estimand9["family"] == "F6"
    assert 0 <= out.estimand9["p_value"] <= 1        # the proposed formula can be exactly 0 (question Q1)


def test_rulebook_adequacy_and_certified_minority():
    rng = np.random.default_rng(3)
    patients = np.arange(200)
    draws = make_draws(patients, R, 20260906)
    d = (rng.uniform(size=200) < 0.2).astype(int)
    o = np.where(rng.uniform(size=200) < 0.9, d, 1 - d)
    route = np.where(rng.uniform(size=200) < 0.5, "CERTIFIED", "UNCERTIFIED")
    records = [{"tier": "PROVISIONAL", "matched": 15, "wilson_lb": 0.62},     # 13/15: CERTIFIED-minority
               {"tier": "CERTIFIED", "matched": 60, "wilson_lb": 0.85},
               {"tier": "UNCERTIFIED", "matched": 15, "wilson_lb": 0.55}]     # 12/15: not
    out = es.rulebook_adequacy(tiers=[r["tier"] for r in records], consequents=[1, 0, 1], records=records, o=o,
                               d=d, route_tier=route, patients=patients, draws=draws)
    assert out["criterion_1"]["met"] is False and out["criterion_1_minority"]["met"] is True
    assert out["criterion_1_minority"]["certified_minority_rules"] == [0]
    assert out["criterion_2"]["met"] is True and out["criterion_2"]["balanced_fidelity"]["lower"] >= 0.7
    assert 0.3 < out["criterion_3"]["certified_coverage"]["estimate"] < 0.7
    assert not es.certified_minority({"tier": "PROVISIONAL", "matched": 40, "wilson_lb": 0.9}, 0)
    with open("configs/v4/rules.yaml", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)["certification"]["certified_minority"]
    assert (cfg["min_matched"], cfg["min_wilson_lower_bound"]) == (es.MINORITY_MIN_MATCHED, es.MINORITY_MIN_WILSON_LB)


def test_balanced_fidelity_e30():
    assert es.balanced_fidelity(np.array([1, 0, 0, 0]), np.array([1, 1, 0, 0])) == pytest.approx(0.75)
    assert np.isnan(es.balanced_fidelity(np.array([1, 1]), np.array([1, 1])))


def test_decision_span_percentile_and_eta():
    rng = np.random.default_rng(4)
    Z = rng.normal(size=(300, 12))
    W = rng.normal(size=(12, 3))
    logit = Z @ (W @ rng.normal(size=3)) + 0.01 * rng.normal(size=300)
    res = decision_span.decision_span_audit(Z[:200], logit[:200], Z[200:], logit[200:], W, n_subspaces=100)
    assert res.percentile == pytest.approx(1.0) and decision_span.NULL_SEED == 20260924
    assert decision_span.eta_outside_span(W @ np.ones(3), W) == pytest.approx(0.0, abs=1e-12)
    w_out = rng.normal(size=12)
    q = np.linalg.qr(W)[0]
    w_out -= q @ (q.T @ w_out)
    assert decision_span.eta_outside_span(w_out, W) == pytest.approx(1.0)
    V, sd, w = rng.normal(size=(5, 3)), rng.uniform(1, 2, 5), rng.normal(size=5)
    np.testing.assert_allclose(decision_span.head_direction_in_z(V, sd, w), V.T @ (w * sd))


def test_controls_are_reproducible_permutation_nulls():
    rng = np.random.default_rng(5)
    n = 120
    A = rng.normal(size=(n, 6))
    B = (A @ rng.normal(size=(6, 2))) + 0.1 * rng.normal(size=(n, 2))
    M = np.ones_like(B, dtype=bool)
    groups = np.arange(n)
    seen = []

    def rho_fn(t):
        seen.append(t)
        return float(np.corrcoef(t.predict_scores(A)[:, 0], B[:, 0])[0, 1])

    a = controls.permuted_b_control(A, B, M, groups, ["fraction", "fraction"], rho_fn=rho_fn, observed=0.99,
                                    n_permutations=5)
    b = controls.permuted_b_control(A, B, M, groups, ["fraction", "fraction"], rho_fn=rho_fn, n_permutations=5)
    np.testing.assert_array_equal(a.values, b.values)
    assert a.to_dict()["share_null_at_or_above_observed"] == 0.0
    d = np.array([0] * 30 + [1] * 10)
    null = controls.permuted_label_control(d, chain_fn=lambda x: {"positives_first10": float(x[:10].sum())},
                                           n_permutations=20)
    assert null["positives_first10"].values.mean() < 10
    model = controls.random_encoder("cnxt_grid", 2)
    assert model.training is False
