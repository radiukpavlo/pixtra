"""The descriptive decision-conditioned presence reference (``eval.presence_reference``; PI FINAL 1426, option A;
implementation contract v1, clause 6) on synthetic arrays only: a hand-computed reference, pure group signal, extra
within-group signal, unequal studies per patient on the shared draws, alignment, missing groups, masked centroids,
zero losses and SDs, a withdrawn rho, no evaluation-label fitting and no change to rho. Algorithm tests, never
results."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from cxr_audit.eval import estimands as es
from cxr_audit.eval import presence_reference as pr
from cxr_audit.eval.bootstrap import (
    make_draws,
    patient_means,
    percentile_interval,
    weighted_patient_mean,
)

TARGETS = [t for ts in es.PRIMARY_FAMILIES.values() for t in ts]
CENTROIDS = list(es.PRIMARY_FAMILIES["centroid"])


def _world(seed=0, n_pat=90, n_tr=200, unequal=False, model="noisy"):
    """Train and test B driven by a binary decision: positive rows have larger values; the model predicts the test
    values with noise (``"noisy"``), exactly the decision-group means (``"reference"``) or almost exactly
    (``"close"``)."""

    rng = np.random.default_rng(seed)
    per = rng.integers(1, 5, n_pat) if unequal else np.full(n_pat, 2)
    patients = np.repeat(np.arange(n_pat), per)
    rows = patients.size
    d_tr = (rng.uniform(size=n_tr) < 0.5).astype(int)
    d_te = (rng.uniform(size=rows) < 0.5).astype(int)
    y_tr = 0.3 * d_tr[:, None] + rng.normal(scale=0.1, size=(n_tr, len(TARGETS)))
    y = 0.3 * d_te[:, None] + rng.normal(scale=0.1, size=(rows, len(TARGETS)))
    obs_tr, obs = np.ones(y_tr.shape, bool), np.ones(y.shape, bool)
    means = pr.group_means(y_tr, obs_tr, d_tr, TARGETS)
    ref = np.column_stack([np.where(d_te == 1, means[t].means[1], means[t].means[0]) for t in TARGETS])
    yhat = {"noisy": y + rng.normal(scale=0.12, size=y.shape), "reference": ref,
            "close": y + rng.normal(scale=0.01, size=y.shape)}[model]
    draws = make_draws(patients)
    errs = {t: es.target_errors(t, y[:, j], yhat[:, j], obs[:, j], float(y_tr[:, j].mean()),
                                float(y_tr[:, j].std(ddof=1)), patients, draws) for j, t in enumerate(TARGETS)}
    return {"patients": patients, "draws": draws, "d_tr": d_tr, "d_te": d_te, "y_tr": y_tr, "y": y, "obs_tr": obs_tr,
            "obs": obs, "yhat": yhat, "errs": errs, "means": means, "ref": ref}


def _run(w, means=None, d_te=None, y=None, obs=None):
    means = w["means"] if means is None else means
    ref, reasons = pr.reference_errors(w["errs"], w["y"] if y is None else y, w["obs"] if obs is None else obs,
                                       w["d_te"] if d_te is None else d_te, means, w["patients"], w["draws"], TARGETS)
    rho = es.primary_rho(w["errs"], w["draws"])
    return pr.presence_reference(w["errs"], ref, reasons, rho, w["draws"]), ref, rho


def _pw_mae(err, patients):
    """Patient-weighted mean absolute error by hand: the mean over patients of each patient's mean |error|."""

    keys = np.unique(patients)
    return float(np.mean([np.abs(err[patients == k]).mean() for k in keys]))


def test_a_hand_computed_reference():
    w = _world(unequal=True)
    res, _ref, _ = _run(w)
    for j, t in enumerate(TARGETS):
        m0 = w["y_tr"][w["d_tr"] == 0, j].mean()
        m1 = w["y_tr"][w["d_tr"] == 1, j].mean()
        assert w["means"][t].means == pytest.approx({0: m0, 1: m1})
        pred = np.where(w["d_te"] == 1, m1, m0)
        sd = w["y_tr"][:, j].std(ddof=1)
        ridge, refm = _pw_mae(w["yhat"][:, j] - w["y"][:, j], w["patients"]), _pw_mae(pred - w["y"][:, j],
                                                                                     w["patients"])
        assert res.per_target[t] == pytest.approx(1 - ridge / refm, rel=1e-12)
        assert res.mae_ridge[t].estimate == pytest.approx(ridge / sd, rel=1e-12)
        assert res.mae_reference[t].estimate == pytest.approx(refm / sd, rel=1e-12)
    fam = {f: np.mean([res.per_target[t] for t in ts]) for f, ts in es.PRIMARY_FAMILIES.items()}
    assert res.interval.estimate == pytest.approx(np.mean(list(fam.values())), rel=1e-12)
    assert {f: iv.estimate for f, iv in res.per_family.items()} == pytest.approx(fam, rel=1e-12)
    assert res.status == "ok" and res.families == {f: tuple(ts) for f, ts in es.PRIMARY_FAMILIES.items()}


def test_pure_decision_group_signal_gives_no_reduction_beyond_the_reference():
    w = _world(model="reference")
    res, _, rho = _run(w)
    assert rho.interval.estimate > 0.2                       # the group signal beats the global mean ...
    assert all(v == pytest.approx(0.0, abs=1e-12) for v in res.per_target.values())   # ... but not the reference
    assert res.interval.estimate == pytest.approx(0.0, abs=1e-12)
    assert res.interval.lower == pytest.approx(0.0, abs=1e-12) and res.interval.upper == pytest.approx(0.0, abs=1e-12)


def test_extra_within_group_signal_gives_a_positive_reduction():
    w = _world(model="close")
    res, _, _ = _run(w)
    assert res.status == "ok" and res.interval.lower > 0.5


def test_unequal_studies_per_patient_use_rho_weighting_and_the_shared_draws():
    w = _world(unequal=True)
    res, ref, _ = _run(w)
    draws = w["draws"]
    reps = []
    for ts in es.PRIMARY_FAMILIES.values():
        vals = []
        for t in ts:
            te = ref[t]
            pm_m, has = patient_means(np.abs(te.err_model), te.codes, draws.n_patients)
            pm_r, _ = patient_means(np.abs(te.err_mean), te.codes, draws.n_patients)
            vals.append(1 - weighted_patient_mean(pm_m, has, draws.counts) / weighted_patient_mean(pm_r, has,
                                                                                                   draws.counts))
        reps.append(np.mean(vals, axis=0))
    manual = percentile_interval(res.interval.estimate, np.mean(reps, axis=0))
    assert (res.interval.lower, res.interval.upper) == pytest.approx((manual.lower, manual.upper), rel=1e-12)
    assert res.interval.replicates == draws.replicates == 2000
    j = 0
    rows_mean = 1 - np.abs(w["errs"][TARGETS[j]].err_model).mean() / np.abs(ref[TARGETS[j]].err_mean).mean()
    assert abs(rows_mean - res.per_target[TARGETS[j]]) > 1e-6     # row weighting would differ


def test_ids_are_aligned_and_repeated_missing_or_non_binary_inputs_are_refused():
    assert pr.index_of(["b", "a"], ["a", "b", "c"], "x").tolist() == [1, 0]
    with pytest.raises(pr.PresenceRefusal, match="repeated"):
        pr.index_of(["a", "a"], ["a", "b"], "x")
    with pytest.raises(pr.PresenceRefusal, match="repeated"):
        pr.index_of(["a"], ["a", "a"], "x")
    with pytest.raises(pr.PresenceRefusal, match="missing"):
        pr.index_of(["z"], ["a", "b"], "x")
    with pytest.raises(pr.PresenceRefusal, match="binary"):
        pr.group_means(np.zeros((3, 1)), np.ones((3, 1), bool), np.array([0, 1, 2]), ["t"])
    with pytest.raises(pr.PresenceRefusal, match="binary"):
        pr.group_means(np.zeros((3, 1)), np.ones((3, 1), bool), np.array([0, 1]), ["t"])


def test_rows_other_than_rhos_observed_rows_are_refused():
    w = _world()
    obs = w["obs"].copy()
    obs[0, 0] = False
    with pytest.raises(pr.PresenceRefusal, match="not rho's observed rows"):
        _run(w, obs=obs)


def test_a_missing_train_decision_group_is_ne_never_the_global_mean():
    w = _world()
    means = pr.group_means(w["y_tr"], w["obs_tr"], np.ones_like(w["d_tr"]), TARGETS)
    assert all(m.status == "NE" and m.reason == "missing_train_decision_group_0" and np.isnan(m.means[0])
               for m in means.values())
    res, ref, _ = _run(w, means=means)
    assert ref == {} and res.status == "NE" and res.reason.startswith("accompanying_rho_target_set_unusable:")
    assert np.isnan(res.interval.estimate) and all(iv.status == "NE" for iv in res.per_family.values())
    assert all(res.mae_reference[t].reason == "missing_train_decision_group_0" for t in TARGETS)


def test_a_masked_centroid_is_never_imputed_to_zero():
    w = _world()
    obs_tr = w["obs_tr"].copy()
    y_tr = w["y_tr"].copy()
    for t in CENTROIDS:                                      # centroids observed on positive training rows only
        j = TARGETS.index(t)
        obs_tr[w["d_tr"] == 0, j] = False
        y_tr[w["d_tr"] == 0, j] = 0.0
    means = pr.group_means(y_tr, obs_tr, w["d_tr"], TARGETS)
    for t in CENTROIDS:
        assert means[t].status == "NE" and np.isnan(means[t].means[0]) and means[t].counts[0] == 0
    union = means["box_union_fraction"]
    assert union.status == "OK" and union.counts == {0: int((w["d_tr"] == 0).sum()), 1: int(w["d_tr"].sum())}
    res, _, _ = _run(w, means=means)
    assert res.status == "NE" and res.per_family["centroid"].status == "NE"
    assert res.per_family["union"].status == "ok" and res.per_family["band"].status == "ok"


def test_zero_reference_loss_zero_sd_and_a_withdrawn_rho():
    w = _world()
    t = "box_union_fraction"
    j = TARGETS.index(t)
    y = w["y"].copy()
    y[:, j] = w["ref"][:, j]                                 # the reference is exact on this target
    errs = dict(w["errs"])
    errs[t] = es.target_errors(t, y[:, j], w["yhat"][:, j], w["obs"][:, j],
                               float(w["y_tr"][:, j].mean()), float(w["y_tr"][:, j].std(ddof=1)), w["patients"],
                               w["draws"])
    res, _, _ = _run({**w, "errs": errs}, y=y)
    assert res.per_target[t] is None and res.target_reasons[t] == "zero_reference_loss"
    assert res.status == "NE" and res.reason == f"accompanying_rho_target_set_unusable:{t}"
    errs = dict(w["errs"])
    errs[t] = es.TargetErrors(t, errs[t].codes, errs[t].err_model, errs[t].err_mean, 0.0)   # zero training SD
    res, _, rho = _run({**w, "errs": errs})
    assert "union" not in rho.families and "union" not in res.families and t not in res.mae_ridge
    assert res.status == "ok"                                # rho's own two families, never another set
    errs = {k: v for k, v in w["errs"].items() if k in es.PRIMARY_FAMILIES["band"]}      # one family only
    res, _, rho = _run({**w, "errs": errs})
    assert rho.status == "NE" and res.status == "NE"
    assert res.reason == "accompanying_rho_NE:fewer_than_two_estimable_families_or_targets"


def test_no_mean_is_fitted_on_evaluation_rows():
    w = _world()
    shifted = w["y"] + 5.0
    errs = {t: es.target_errors(t, shifted[:, j], w["yhat"][:, j] + 5.0, w["obs"][:, j],
                                float(w["y_tr"][:, j].mean()), float(w["y_tr"][:, j].std(ddof=1)), w["patients"],
                                w["draws"]) for j, t in enumerate(TARGETS)}
    _, ref0, _ = _run(w)
    _, ref1, _ = _run({**w, "errs": errs}, y=shifted)
    for j, t in enumerate(TARGETS):                          # the predictions err + y depend on training rows only
        np.testing.assert_allclose(ref0[t].err_mean + w["y"][:, j], ref1[t].err_mean + shifted[:, j], atol=1e-12)


def test_rho_and_its_errors_are_left_unchanged():
    w = _world()
    before = copy.deepcopy(w["errs"])
    rho = es.primary_rho(w["errs"], w["draws"])
    snapshot = (rho.interval, rho.replicates.copy(), dict(rho.families), dict(rho.per_target))
    ref, reasons = pr.reference_errors(w["errs"], w["y"], w["obs"], w["d_te"], w["means"], w["patients"], w["draws"],
                                       TARGETS)
    pr.presence_reference(w["errs"], ref, reasons, rho, w["draws"])
    assert (rho.interval, dict(rho.families), dict(rho.per_target)) == (snapshot[0], snapshot[2], snapshot[3])
    np.testing.assert_array_equal(rho.replicates, snapshot[1])
    for t, te in before.items():
        for name in ("codes", "err_model", "err_mean"):
            np.testing.assert_array_equal(getattr(w["errs"][t], name), getattr(te, name))
        assert ref[t].err_model is w["errs"][t].err_model and ref[t].train_sd == te.train_sd


def test_the_definitions_and_limitation_travel_with_the_result():
    res, _, _ = _run(_world())
    out = res.to_dict()
    assert out["limitation"] == pr.LIMITATION and "imperfect proxy for presence" in pr.LIMITATION
    assert "training-pilot history only" in pr.LIMITATION
    assert set(out["definitions"]) == {"reference", pr.MAE_RIDGE, pr.MAE_REFERENCE, pr.RHO}
    assert pr.ESTIMANDS == ("presence_reference.rho", "presence_reference.rho_family", "presence_reference.mae_ridge",
                            "presence_reference.mae_reference")
