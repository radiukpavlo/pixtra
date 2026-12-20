"""§9.5 decoders and the Boolean logistic calibrator (``transition.decoders``) and their use by the symbolic chain:
domain projection and blocking before WEDD, calibrated Boolean states, frozen decoders in every decision frame and the
route code of a blocked antecedent. Synthetic arrays only."""

from __future__ import annotations

import dataclasses
import re
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from cxr_audit.config import repo_root
from cxr_audit.eval.bootstrap import SEED
from cxr_audit.semtra import wedd
from cxr_audit.semtra.discovery import (
    Attribute,
    decision_frame,
    decoder_of,
    domain_blocked,
    fit_attribute,
)
from cxr_audit.stageio.contract import ContractError, load_registry
from cxr_audit.stageio.fitting import (
    check_decoders,
    decoding_log,
    fit_calibrators,
    receipt_decoders,
    require_calibrated,
    require_calibrator_config,
)
from cxr_audit.stageio.freeze import FreezeError, _check_decoders_s12
from cxr_audit.stageio.layout import Layout, write_json
from cxr_audit.stageio.stability import refit_decoder
from cxr_audit.transition import decoders as dc

N = 400
BOUNDED = {"rule": "bounded", "lower": 0.0, "upper": 1.0, "tolerance": 0.05}


def logistic(a: float, b: float, status: str = dc.CALIBRATOR_OK) -> dict:
    return {"rule": "logistic", "a": a, "b": b, "calibrator_status": status}


# --- decoding ------------------------------------------------------------------------------------------------------

def test_bounded_geometry_blocks_beyond_five_percent_and_projects_the_rest():
    x = np.array([-0.06, -0.05, -0.01, 0.5, 1.02, 1.051, np.nan, np.inf])
    out = dc.decode(BOUNDED, x)
    assert out.blocked.tolist() == [True, False, False, False, False, True, False, False]
    assert out.projected.tolist() == [False, True, True, False, True, False, False, False]
    np.testing.assert_array_equal(out.values, [np.nan, 0.0, 0.0, 0.5, 1.0, np.nan, np.nan, np.nan])
    assert out.summary() == {"n": 8, "n_finite": 6, "n_blocked": 2, "n_projected": 3, "n_below_domain": 3,
                             "n_above_domain": 2}


def test_counts_block_below_minus_point_one_floor_at_zero_and_are_never_rounded():
    spec = {"rule": "count", "floor": 0.0, "block_below": -0.1, "domain_upper": 3.0}
    out = dc.decode(spec, [-0.11, -0.1, -0.05, 0.4, 3.6, np.nan])
    assert out.blocked.tolist() == [True, False, False, False, False, False]
    np.testing.assert_array_equal(out.values, [np.nan, 0.0, 0.0, 0.4, 3.6, np.nan])
    assert out.summary()["n_above_domain"] == 1 and out.summary()["n_projected"] == 2   # upper bound logged (DQ1)


def test_the_count_rule_branch_by_branch():
    # DQ1 (Codex review of ec6e489): zero floor, block below -0.1, no rounding, a finite upper domain logged only
    spec = dc.decoder_spec(load_registry()["core_zone_count"])
    assert spec == {"rule": "count", "floor": 0.0, "block_below": -0.1, "domain_upper": 3.0}
    blocked = dc.decode(spec, [-0.5, -0.1000001])                       # strictly below -0.1: blocked, unavailable
    assert blocked.blocked.all() and np.isnan(blocked.values).all() and not blocked.projected.any()
    floored = dc.decode(spec, [-0.1, -0.03, 0.0])                       # -0.1 <= x < 0: floored at zero, logged
    np.testing.assert_array_equal(floored.values, [0.0, 0.0, 0.0])
    assert floored.projected.tolist() == [True, True, False] and not floored.blocked.any()
    kept = dc.decode(spec, [0.4, 1.49, 2.5, 2.999])                     # inside the domain: never rounded
    np.testing.assert_array_equal(kept.values, [0.4, 1.49, 2.5, 2.999])
    assert not (kept.projected | kept.blocked | kept.above).any()
    above = dc.decode(spec, [3.2, 3.16, 10.0])                          # above the upper domain: logged, not applied
    np.testing.assert_array_equal(above.values, [3.2, 3.16, 10.0])     # no clip, no 5 % block of bounded geometry
    assert above.above.all() and not (above.blocked | above.projected).any()
    assert dc.decode(dc.decoder_spec(load_registry()["box_n"]), [50.0]).summary()["n_above_domain"] == 0  # no upper
    missing = dc.decode(spec, [np.nan, np.inf, -np.inf])                # non-finite: unavailable, not blocked
    assert np.isnan(missing.values).all() and not missing.blocked.any() and missing.summary()["n_finite"] == 0
    log = decoding_log({"core_zone_count": spec}, ["core_zone_count"], np.array([[-0.2], [-0.05], [1.5], [4.0]]))
    assert log["core_zone_count"] == {"n": 4, "n_finite": 4, "n_blocked": 1, "n_projected": 1, "n_below_domain": 2,
                                      "n_above_domain": 1}


def test_identity_and_logistic_decoders():
    np.testing.assert_array_equal(dc.symbolic(None, [0.2, np.inf, -3.0]), [0.2, np.nan, -3.0])
    out = dc.decode(logistic(2.0, -1.0), [-0.5, 0.5, 1.5, np.nan])
    np.testing.assert_allclose(out.values[:3], 1.0 / (1.0 + np.exp(-(2.0 * np.array([-0.5, 0.5, 1.5]) - 1.0))))
    assert np.isnan(out.values[3]) and not out.blocked.any()
    assert out.summary()["n_below_domain"] == 1 and out.summary()["n_above_domain"] == 1   # out-of-range scores
    with pytest.raises(ValueError, match="states are undefined"):
        dc.decode(logistic(0.0, 0.1, dc.SLOPE_ZERO), [0.3])


COUNT = {"rule": "count", "floor": 0.0, "block_below": -0.1, "domain_upper": 3.0}


@pytest.mark.parametrize("spec, match", [
    ({"rule": "clip"}, "unknown decoder rule"),
    ({"rule": "bounded", "lower": 1.0, "upper": 0.0}, "lower < upper"),
    (logistic(0.0, 0.0), "slope a > 0"),
    # hardening (Codex review of ec6e489): statuses, numerical types and the frozen domain parameters
    ({"rule": "logistic", "a": 2.0, "b": -1.0}, "unknown calibrator status None"),
    (logistic(2.0, -1.0, "CONVERGED"), "unknown calibrator status 'CONVERGED'"),
    (logistic(2.0, -1.0, "ok"), "unknown calibrator status"),
    (logistic(True, -1.0), "slope a > 0"),
    (logistic("2.0", -1.0), "slope a > 0"),
    (logistic(2.0, None), "slope a > 0"),
    (logistic(np.inf, -1.0), "slope a > 0"),
    (logistic(2.0, np.nan), "slope a > 0"),
    (logistic(0.5, -1.0, dc.SLOPE_ZERO), "needs a = 0"),
    (logistic(0.0, None, dc.SLOPE_ZERO), "needs a = 0"),
    (logistic(False, -1.0, dc.SLOPE_ZERO), "needs a = 0"),
    (logistic(0.0, np.inf, dc.SLOPE_ZERO), "needs a = 0"),
    (logistic(0.0, 0.1, dc.SEPARATION), "has no slope or intercept"),
    (logistic(None, 0.0, dc.CALIBRATOR_NE), "has no slope or intercept"),
    ({**BOUNDED, "lower": True}, "lower < upper"),
    ({**BOUNDED, "upper": "1"}, "lower < upper"),
    ({**BOUNDED, "upper": np.inf}, "lower < upper"),
    ({**BOUNDED, "tolerance": 0.1}, "frozen tolerance"),
    ({key: v for key, v in BOUNDED.items() if key != "tolerance"}, "frozen tolerance"),
    ({**COUNT, "domain_upper": np.inf}, "None or a finite number"),
    ({**COUNT, "domain_upper": np.nan}, "None or a finite number"),
    ({**COUNT, "domain_upper": "3"}, "None or a finite number"),
    ({**COUNT, "domain_upper": True}, "None or a finite number"),
    ({**COUNT, "block_below": -0.2}, "frozen floor"),
    ({**COUNT, "floor": 1.0}, "frozen floor"),
    ({"rule": "count", "domain_upper": 3.0}, "frozen floor"),
    ([("rule", "identity")], "unknown decoder rule None"),
])
def test_incomplete_specs_are_refused(spec, match):
    with pytest.raises(ValueError, match=match):
        dc.check_spec(spec)


def test_complete_specs_pass_and_the_frozen_parameters_are_the_recipe():
    for spec in (dc.IDENTITY, BOUNDED, COUNT, {**COUNT, "domain_upper": None}, logistic(2.0, -1.0),
                 logistic(np.float64(2.0), 1), logistic(0.0, -0.4, dc.SLOPE_ZERO), logistic(None, None, dc.SEPARATION),
                 logistic(None, None, dc.CALIBRATOR_NE)):
        dc.check_spec(spec)
    recipe = yaml.safe_load((repo_root() / "configs" / "transition.yaml").read_text(encoding="utf-8"))["decoders"]
    assert recipe["fraction_domain_guard_relative_width"] == dc.DOMAIN_TOLERANCE
    assert recipe["count_negative_guard"] == dc.COUNT_BLOCK_BELOW
    assert recipe["count_zero_floor"] is True and dc.COUNT_FLOOR == 0.0
    assert recipe["fraction_projection"] == "clip_to_domain" and recipe["round_counts_before_wedd"] is False


# --- calibrator ----------------------------------------------------------------------------------------------------

def test_calibrator_is_the_constrained_maximum_likelihood_fit():
    rng = np.random.default_rng(3)
    s = rng.uniform(-0.5, 1.5, 4000)
    y = (rng.uniform(size=s.size) < 1.0 / (1.0 + np.exp(-(3.0 * s - 1.5)))).astype(float)
    cal = dc.fit_calibrator(s, y)
    assert cal["status"] == dc.CALIBRATOR_OK and cal["n"] == 4000 and cal["n_positive"] == int(y.sum())
    p = 1.0 / (1.0 + np.exp(-(cal["a"] * s + cal["b"])))
    assert abs(np.sum(y - p)) < 1e-6 and abs(np.sum((y - p) * s)) < 1e-6           # score equations hold
    assert abs(cal["a"] - 3.0) < 0.4 and abs(cal["b"] + 1.5) < 0.3


def test_calibrator_slope_zero_separation_and_degenerate_rows_are_typed():
    s = np.linspace(0.0, 1.0, 50)
    neg = dc.fit_calibrator(s, (np.random.default_rng(1).uniform(size=50) < 0.8 - 0.6 * s).astype(float))
    assert neg["status"] == dc.SLOPE_ZERO and neg["a"] == 0.0
    assert neg["b"] == pytest.approx(np.log(neg["n_positive"] / (50 - neg["n_positive"])))
    assert dc.fit_calibrator(s, (s > 0.5).astype(float))["status"] == dc.SEPARATION
    assert dc.fit_calibrator(s, (s < 0.5).astype(float))["status"] == dc.SLOPE_ZERO     # reversed separation
    assert dc.fit_calibrator(s, np.ones(50))["reason"] == "calibrator_one_class"
    assert dc.fit_calibrator([], [])["reason"] == "calibrator_no_rows"
    with pytest.raises(ValueError, match="0/1 reference"):
        dc.fit_calibrator(s, np.full(50, 0.5))


def test_constant_scores_with_both_classes_are_slope_zero_not_separation():
    # Codex review of ec6e489, R1: equal scores satisfy neg.max() <= pos.min(), yet the intercept-only maximum is finite
    rng = np.random.default_rng(21)
    for value in (0.0, 0.37, -2.5):
        y = (rng.uniform(size=60) < 0.3).astype(float)
        assert 0.0 < y.mean() < 1.0
        cal = dc.fit_calibrator(np.full(60, value), y)
        assert cal["status"] == dc.SLOPE_ZERO and cal["a"] == 0.0 and cal["n"] == 60
        assert cal["b"] == pytest.approx(np.log(y.mean() / (1.0 - y.mean())))
        assert cal["reason"] == "constant_scores_slope_zero_no_reconstructed_boolean_states"
        dc.check_spec(dc.decoder_spec(SimpleNamespace(name="b", kind="bool"), cal))
    assert dc.fit_calibrator(np.full(10, 0.4), np.zeros(10))["reason"] == "calibrator_one_class"   # one class first
    s = np.linspace(0.0, 1.0, 21)                                   # the separation controls are unchanged
    complete = dc.fit_calibrator(s, (s > 0.5).astype(float))
    assert complete["status"] == dc.SEPARATION and complete["a"] is None and complete["b"] is None
    ties = np.r_[s, 0.5, 0.5]                                        # quasi-complete: classes meet at one score
    assert dc.fit_calibrator(ties, np.r_[(s > 0.5).astype(float), 0.0, 1.0])["status"] == dc.SEPARATION
    assert dc.fit_calibrator(ties, np.r_[(s < 0.5).astype(float), 1.0, 0.0])["status"] == dc.SLOPE_ZERO  # reversed
    assert dc.fit_calibrator([], [])["status"] == dc.CALIBRATOR_NE


def test_a_subnormal_spread_is_typed_without_floating_point_warnings():
    # Stream 3 internal review of the decoder group, nit (d): unequal scores whose spread underflows; R1 semantics
    # unchanged
    y = np.tile([0.0, 1.0, 1.0, 0.0], 15)                                   # both classes at both scores
    s = np.tile([0.0, 0.0, 5e-324, 5e-324], 15)
    with warnings.catch_warnings(), np.errstate(all="raise"):
        warnings.simplefilter("error")
        cal = dc.fit_calibrator(s, y)
        assert cal["status"] == dc.CALIBRATOR_NE and cal["reason"] == "calibrator_not_converged"
        assert cal["a"] is None and cal["b"] is None
        assert dc.fit_calibrator(np.full(60, 5e-324), y)["status"] == dc.SLOPE_ZERO   # exactly equal: R1
        rng = np.random.default_rng(3)
        x = rng.uniform(-0.5, 1.5, 2000)
        ok = dc.fit_calibrator(x, (rng.uniform(size=x.size) < 1.0 / (1.0 + np.exp(-(3.0 * x - 1.5)))).astype(float))
    assert ok["status"] == dc.CALIBRATOR_OK and np.isfinite([ok["a"], ok["b"]]).all()


def test_s12_calibrators_use_only_the_observed_anchor_rows():
    feats = [SimpleNamespace(name="b1", kind="bool"), SimpleNamespace(name="f1", kind="fraction")]
    rng = np.random.default_rng(8)
    s = rng.uniform(0.0, 1.0, 300)
    B = np.column_stack([(rng.uniform(size=300) < s).astype(float), s])
    M = np.ones_like(B, dtype=bool)
    M[:100, 0] = False
    anchors = np.arange(300) % 3 != 0
    cals = fit_calibrators(feats, np.column_stack([s, s]), B, M, anchors)
    assert set(cals) == {"b1"} and cals["b1"]["n"] == int((anchors & M[:, 0]).sum())
    decoders = {"b1": logistic(cals["b1"]["a"], cals["b1"]["b"]), "f1": BOUNDED}
    log = decoding_log({**decoders, "b1": logistic(None, None, dc.SEPARATION)}, ["b1", "f1"], np.column_stack([s, s]))
    assert log["b1"] == {"status": dc.SEPARATION} and log["f1"]["n_blocked"] == 0
    with pytest.raises(ValueError, match="unknown calibrator status"):          # an arbitrary status is not a spec
        decoding_log({**decoders, "b1": logistic(None, None, "SKIPPED")}, ["b1", "f1"], np.column_stack([s, s]))


# --- registry ------------------------------------------------------------------------------------------------------

def test_decoder_specs_follow_the_registry_domains():
    reg = load_registry()
    assert dc.decoder_spec(reg["box_union_fraction"]) == {**BOUNDED, "tolerance": dc.DOMAIN_TOLERANCE}
    assert dc.decoder_spec(reg["box_n"])["domain_upper"] is None
    assert dc.decoder_spec(reg["core_zone_count"])["domain_upper"] == 3.0
    with pytest.raises(ValueError, match="S12 calibrator"):
        dc.decoder_spec(reg["core_left"])
    assert dc.decoder_spec(reg["core_left"], {"a": 1.0, "b": 0.0, "status": "OK"})["rule"] == "logistic"
    raw = {f["name"]: f.get("domain") for f in yaml.safe_load((repo_root() / "registry" / "semantic_registry.yaml")
                                                              .read_text(encoding="utf-8"))["features"]}
    assert all(reg[n].domain is None for n, d in raw.items() if d == "null_only")


# --- the symbolic chain --------------------------------------------------------------------------------------------

def bounded_attribute(x):
    return Attribute("box_union_fraction", "fraction", None, None, x, x, np.ones(N, bool), x,
                     np.column_stack([x] * 5), BOUNDED)


def test_wedd_reads_decoded_values_and_a_blocked_value_never_matches():
    rng = np.random.default_rng(11)
    x = rng.uniform(0.0, 1.0, N)
    x[:6] = [-0.2, -0.04, 1.03, 1.3, 0.9, 0.1]
    d = (np.clip(x, 0.0, 1.0) > 0.5).astype(int)
    everyone = np.ones(N, bool)
    rec = fit_attribute(bounded_attribute(x), rows=everyone, anchors=everyone, folds=np.arange(N) % 5, d_anchor=d,
                        seed=SEED, max_disagreement=wedd.MAX_OBJECT_DISAGREEMENT)
    assert rec["decoder"] == BOUNDED and rec["eligible"] and rec["predicates"]
    assert rec["decoding"]["n_blocked"] == 2 and rec["decoding"]["n_projected"] == 2
    assert all(0.0 <= c <= 1.0 for c in rec["snapped_cuts"])
    values = pd.DataFrame({"box_union_fraction": x})
    frame = decision_frame(values, {"box_union_fraction": rec})
    assert np.isnan(frame["box_union_fraction"].iloc[[0, 3]]).all() and frame["box_union_fraction"].iloc[2] == 1.0
    reasons = domain_blocked(values, {"box_union_fraction": rec})
    assert reasons[0] == reasons[3] == {"box_union_fraction": dc.ROUTE_CODE}
    assert all(r is None for i, r in enumerate(reasons) if i not in (0, 3))
    symbols = decoder_of(rec).apply(x)
    assert symbols[0] == symbols[3] == wedd.UNAVAILABLE and symbols[2] == symbols[4]


def test_boolean_states_are_fitted_and_applied_on_calibrated_probabilities():
    rng = np.random.default_rng(5)
    x = rng.uniform(-0.3, 1.3, N)
    ref = (rng.uniform(size=N) < np.clip(x, 0.0, 1.0)).astype(float)
    spec = logistic(**{k: dc.fit_calibrator(x, ref)[k] for k in ("a", "b")})
    a = Attribute("pleural_effusion", "bool", None, None, x, ref, np.ones(N, bool), x, np.column_stack([x] * 5), spec)
    everyone = np.ones(N, bool)
    rec = fit_attribute(a, rows=everyone, anchors=everyone, folds=np.arange(N) % 5, d_anchor=ref.astype(int),
                        seed=SEED, max_disagreement=wedd.MAX_OBJECT_DISAGREEMENT)
    assert rec["score_scale"] == "calibrated_out_of_fold_probability" and 0.0 < rec["lower"] <= rec["upper"] < 1.0
    p = dc.symbolic(spec, x)
    expected = wedd.fit_boolean_thresholds(p, ref)
    assert (rec["lower"], rec["upper"]) == (expected.lower, expected.upper)
    frame = decision_frame(pd.DataFrame({"pleural_effusion": x}), {"pleural_effusion": rec})
    assert frame["pleural_effusion"].tolist() == wedd.boolean_states(p, (rec["lower"], rec["upper"])).tolist()
    assert rec["decoding"]["n_below_domain"] == int((x < 0).sum())


def test_a_boolean_without_an_ok_calibrator_gets_no_states_and_a_real_s14_refuses():
    # a held status (separation); the decided slope-zero reason (K38) is tested in test_a7_dq2_slope_zero
    x = np.random.default_rng(2).uniform(0.0, 1.0, N)
    a = Attribute("pleural_effusion", "bool", None, None, x, (x > 0.5).astype(float), np.ones(N, bool), x,
                  np.column_stack([x] * 5), logistic(None, None, dc.SEPARATION))
    everyone = np.ones(N, bool)
    rec = fit_attribute(a, rows=everyone, anchors=everyone, folds=np.arange(N) % 5, d_anchor=(x > 0.5).astype(int),
                        seed=SEED, max_disagreement=wedd.MAX_OBJECT_DISAGREEMENT)
    assert not rec["eligible"] and rec["predicates"] == [] and rec["reasons"] == [f"calibrator_{dc.SEPARATION}"]
    feats = [SimpleNamespace(name="pleural_effusion")]
    decoders = {"pleural_effusion": a.decoder}
    with pytest.raises(ContractError, match=f"calibrators held, S14 refused: .*{dc.SEPARATION}"):
        require_calibrated(SimpleNamespace(synthetic=False), feats, decoders)
    require_calibrated(SimpleNamespace(synthetic=True), feats, decoders)
    with pytest.raises(ValueError, match="unknown calibrator status"):          # an arbitrary status is refused
        fit_attribute(dataclasses.replace(a, decoder=logistic(None, None, "SKIPPED")), rows=everyone,
                      anchors=everyone, folds=np.arange(N) % 5, d_anchor=(x > 0.5).astype(int), seed=SEED,
                      max_disagreement=wedd.MAX_OBJECT_DISAGREEMENT)


def test_measured_oracle_decodes_by_the_identity():
    x = np.random.default_rng(4).uniform(-0.2, 1.2, N)
    a = bounded_attribute(x)
    everyone = np.ones(N, bool)
    rec = fit_attribute(a, rows=everyone, anchors=everyone, folds=np.arange(N) % 5,
                        d_anchor=(x > 0.5).astype(int), seed=SEED, max_disagreement=wedd.MAX_OBJECT_DISAGREEMENT,
                        measured=True)
    assert rec["decoder"] == dc.IDENTITY and "decoding" not in rec


def test_refits_recalibrate_booleans_and_keep_domain_decoders():
    rng = np.random.default_rng(6)
    s = rng.uniform(0.0, 1.0, 200)
    y = (rng.uniform(size=200) < s).astype(float)
    ones = np.ones(200, bool)
    assert refit_decoder(BOUNDED, s, y, ones, ones) is BOUNDED and refit_decoder(None, s, y, ones, ones) is None
    spec = refit_decoder(logistic(9.0, 9.0), s, y, ones, ones)
    cal = dc.fit_calibrator(s, y)
    assert spec == {"rule": "logistic", "a": cal["a"], "b": cal["b"], "calibrator_status": cal["status"]}


# --- frozen records ------------------------------------------------------------------------------------------------

def test_frozen_records_and_the_s12_receipt_must_carry_complete_decoders():
    with pytest.raises(ContractError, match="no §9.5 decoder"):
        check_decoders({"box_union_fraction": {"kind": "fraction", "predicates": [{}]}})
    with pytest.raises(ContractError, match="lower < upper"):
        check_decoders({"box_union_fraction": {"decoder": {"rule": "bounded", "lower": 0.0, "upper": 0.0}}})
    ctx = SimpleNamespace(registry=load_registry())
    cal = {"a": 2.0, "b": -1.0, "status": "OK"}
    good = {"targets": ["core_left", "box_union_fraction"], "calibrators": {"core_left": cal},
            "decoders": {"core_left": logistic(2.0, -1.0), "box_union_fraction": BOUNDED}}
    _check_decoders_s12(ctx, good)
    for bad, match in (({**good, "calibrators": {}}, "one §9.5 calibrator per Boolean"),
                       ({**good, "decoders": {"core_left": logistic(2.0, -1.0)}}, "for every target"),
                       ({**good, "decoders": {**good["decoders"], "core_left": logistic(3.0, -1.0)}},
                        "differs from its calibrator"),
                       ({**good, "decoders": {**good["decoders"], "box_union_fraction": {**BOUNDED, "upper": 2.0}}},
                        "not the registry's"),
                       ({**good, "decoders": {**good["decoders"], "box_union_fraction": dict(dc.IDENTITY)}},
                        "not the registry's"),
                       ({**good, "decoders": {**good["decoders"], "core_left": BOUNDED}}, "rule logistic"),
                       ({**good, "calibrators": {"core_left": {**cal, "a": 10 ** 400}},           # beyond float range
                         "decoders": {**good["decoders"], "core_left": logistic(10 ** 400, -1.0)}}, "slope a > 0")):
        with pytest.raises(FreezeError, match=match):
            _check_decoders_s12(ctx, bad)


def test_cut_point_decoders_are_bound_to_the_s12_receipt_or_the_identity_at_the_rules_freeze(tmp_path):
    # Stream 3 internal review of the decoder group, finding 3; generated records only
    from cxr_audit.stageio.freeze import _check_cut_points, receipts_of

    ctx = SimpleNamespace(layout=Layout(tmp_path), registry=load_registry())
    write_json(receipts_of(ctx, "cnxt_grid", 17)[1], {"decoders": {"core_left": logistic(2.0, -1.0),
                                                                   "box_union_fraction": BOUNDED},
                                                      "calibrators": {"core_left": {"a": 2.0, "b": -1.0,
                                                                                    "status": "OK"}}})
    path = tmp_path / "cut_points.json"

    def records(kind, **decoders):
        write_json(path, {"cell": "cnxt_grid", "seed": 17, "head": "Y_pcgr_core", "rulebook": kind or "primary",
                          "attributes": {**{n: {"decoder": d, "predicates": [{}]} for n, d in decoders.items()},
                                         "box_n": {"decoder": {"rule": "clip"}, "predicates": []}}})   # not usable
        return _check_cut_points(ctx, "cnxt_grid", 17, "Y_pcgr_core", kind)

    for kind in (None, "companion_label"):                                  # reconstructed substrates
        records(kind, core_left=logistic(2.0, -1.0), box_union_fraction=BOUNDED)(path)
        for bad in ({"box_union_fraction": {**BOUNDED, "lower": -1.0}},     # frozen tolerance, another domain
                    {"core_left": logistic(3.0, -1.0)}, {"box_union_fraction": dict(dc.IDENTITY)}):
            with pytest.raises(FreezeError, match="is not its target's decoder in the S12 receipt"):
                records(kind, **{"core_left": logistic(2.0, -1.0), "box_union_fraction": BOUNDED, **bad})(path)
    for kind in ("measured_b_oracle_d_model", "measured_b_oracle_label"):  # measured B decodes by the identity
        records(kind, core_left=dict(dc.IDENTITY), box_union_fraction=dict(dc.IDENTITY))(path)
        with pytest.raises(FreezeError, match="is not the identity"):
            records(kind, core_left=dict(dc.IDENTITY), box_union_fraction=BOUNDED)(path)
    write_json(receipts_of(ctx, "cnxt_grid", 17)[1], {"targets": []})
    with pytest.raises(FreezeError, match="records no §9.5 decoders"):
        records(None, box_union_fraction=BOUNDED)(path)


def test_the_slope_zero_reason_of_every_cut_point_record_is_bound_to_the_s12_calibrator(tmp_path):
    # Stream 3 internal review of phase 3, L2: a mutated reason on a record without predicates is refused at the rules
    # freeze
    from cxr_audit.stageio.freeze import _check_cut_points, receipts_of

    ctx = SimpleNamespace(layout=Layout(tmp_path), registry=load_registry())
    zero_cal = {"a": 0.0, "b": -0.4, "status": dc.SLOPE_ZERO}
    zero_dec = logistic(0.0, -0.4, dc.SLOPE_ZERO)
    path = tmp_path / "cut_points.json"

    def check(kind, cals, attributes):
        decoders = {"core_left": zero_dec, "core_right": logistic(2.0, -1.0), "box_union_fraction": BOUNDED}
        write_json(receipts_of(ctx, "cnxt_grid", 17)[1], {"decoders": decoders, "calibrators": cals})
        write_json(path, {"cell": "cnxt_grid", "seed": 17, "head": "Y_pcgr_core", "rulebook": kind or "primary",
                          "attributes": attributes})
        _check_cut_points(ctx, "cnxt_grid", 17, "Y_pcgr_core", kind)(path)

    cals = {"core_left": zero_cal, "core_right": {"a": 2.0, "b": -1.0, "status": "OK"}}
    zero_rec = {"kind": "bool", "eligible": False, "decoder": zero_dec, "reasons": [dc.SLOPE_ZERO], "predicates": []}
    ok_rec = {"kind": "bool", "eligible": False, "decoder": logistic(2.0, -1.0), "predicates": [],
              "reasons": ["per_object_disagreement_above_limit"]}
    usable = {"decoder": BOUNDED, "predicates": [{}], "reasons": []}
    good = {"core_left": zero_rec, "core_right": ok_rec, "box_union_fraction": usable}
    for kind in (None, "companion_label"):
        check(kind, cals, good)
        for mutated in ({**good, "core_left": {**zero_rec, "reasons": ["per_object_disagreement_above_limit"]}},
                        {**good, "core_right": {**ok_rec, "reasons": [dc.SLOPE_ZERO]}},          # an OK calibrator
                        {**good, "box_union_fraction": {**usable, "reasons": [dc.SLOPE_ZERO]}}):  # no calibrator
            with pytest.raises(FreezeError, match=f"the reason {dc.SLOPE_ZERO}"):
                check(kind, cals, mutated)
        with pytest.raises(FreezeError, match=f"carries the reason {dc.SLOPE_ZERO}"):    # the receipt says OK
            check(kind, {**cals, "core_left": {"a": 2.0, "b": -1.0, "status": "OK"}}, good)
        with pytest.raises(FreezeError, match="records no §9.5 calibrators"):
            check(kind, None, good)
    measured = {"core_left": {"kind": "bool", "decoder": dict(dc.IDENTITY), "predicates": [{}], "reasons": []}}
    check("measured_b_oracle_d_model", cals, measured)                     # measured B never carries the reason
    with pytest.raises(FreezeError, match=f"carries the reason {dc.SLOPE_ZERO}"):
        check("measured_b_oracle_d_model", cals, {"core_left": {**measured["core_left"], "predicates": [],
                                                                "reasons": [dc.SLOPE_ZERO]}})


def test_s14_reads_only_registry_bound_receipt_decoders(tmp_path):
    ctx = SimpleNamespace(layout=Layout(tmp_path), registry=load_registry())
    receipt = ctx.layout.transition("cnxt_grid", 17, "full").parent.parent / "transition_fit.json"
    count = dc.decoder_spec(ctx.registry["core_zone_count"])
    good = {"core_left": logistic(2.0, -1.0), "box_union_fraction": BOUNDED, "core_zone_count": count}
    write_json(receipt, {"decoders": good})
    assert receipt_decoders(ctx, "cnxt_grid", 17) == good
    for bad, match in (({**good, "core_zone_count": {**count, "domain_upper": None}}, "not the registry's"),
                       ({**good, "box_union_fraction": {**BOUNDED, "lower": -1.0}}, "not the registry's"),
                       ({**good, "core_left": logistic(2.0, -1.0, "FITTED")}, "unknown calibrator status"),
                       ({**good, "not_a_target": dict(dc.IDENTITY)}, "not a registry target"),
                       ({**good, "core_left": logistic(10 ** 400, -1.0)}, "slope a > 0"),         # beyond float range
                       ({**good, "core_zone_count": {**count, "domain_upper": 10 ** 400}}, "None or a finite")):
        write_json(receipt, {"decoders": bad})
        with pytest.raises(ContractError, match=match):
            receipt_decoders(ctx, "cnxt_grid", 17)


# --- C1: the stale calibrator config (Codex review of ec6e489) ------------------------------------------------------

def test_a_real_s12_or_s14_is_held_until_a_reviewed_code_change(tmp_path, monkeypatch):
    from cxr_audit.stageio import fitting
    from cxr_audit.stageio.synthetic import ENV

    hold = re.escape(f"{fitting.CALIBRATOR_CONFIG_HOLD}: configs/transition.yaml bool_calibrator.fit_on (currently "
                     "'validation_select') awaits a dated reviewed amendment and a reviewed code change;") \
        + ".* real runs held$"
    with pytest.raises(ContractError, match=hold):
        require_calibrator_config(SimpleNamespace(synthetic=False))
    require_calibrator_config(SimpleNamespace(synthetic=True))              # synthetic runs are unaffected
    monkeypatch.delenv(ENV, raising=False)
    root = {"run_root": str(tmp_path)}
    for stage, options in ((fitting.transition_stage, {"cell": "cnxt_grid", "seed": 17}),
                           (fitting.rule_discovery_stage, {"cell": "cnxt_grid", "seed": 17}),
                           (fitting.rule_discovery_stage, {"refit_bootstrap": True}),    # every S14 mode, directly
                           (fitting.rule_discovery_stage, {"seed_stability": True, "cell": "cnxt_grid"}),
                           (fitting.rule_discovery_stage, {"freeze": True})):
        with pytest.raises(ContractError, match=fitting.CALIBRATOR_CONFIG_HOLD):
            stage(**root, **options)
    assert not any(tmp_path.iterdir())                                      # held before anything is read or written
