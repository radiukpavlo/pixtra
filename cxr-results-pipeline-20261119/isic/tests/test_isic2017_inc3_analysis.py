"""Synthetic controls for the increment 3 analysis library (Appendix A) and the cross-fitted train analysis step:
planted-signal and null controls, the NE paths, tie rules, decision-record immutability, and the step on a tiny
synthetic study whose 24 fits are run by the real fit step (CPU, tiny stand-in network). No ISIC data; never
study results. Exploratory, not pre-registered."""
from __future__ import annotations

import builtins
import copy
import io
import json
import math
import sys
from pathlib import Path

ISIC = Path(__file__).resolve().parents[1]
for _p in (str(ISIC.parent / "src"), str(ISIC), str(ISIC / "steps"), str(ISIC / "scripts"), str(ISIC / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import analyze_train as AT
import inc3_study as ST
import numpy as np
import pytest
import yaml
from isic2017 import adapter as AD
from isic2017 import analysis as AN
from isic2017 import evaluate as EV
from isic2017 import train as T

CFG = yaml.safe_load(ST.CFG_PATH.read_text(encoding="utf-8"))


def _st(n_boot: int = 200, stab: int = 30) -> dict:
    cfg = copy.deepcopy(CFG)
    cfg["evaluation"]["n_boot"] = n_boot
    cfg["analysis"]["rules"]["stability"]["n_boot"] = stab
    return AN.settings(cfg)


# ------------------------------------------------------------------------------------------------ settings
def test_settings_follow_the_config_and_refuse_a_changed_specification():
    st = AN.settings(CFG)
    assert st["lambdas"] == [0.0, 1e-6, 1e-4, 1e-2, 1e-1, 1.0, 10.0] and st["n_inner"] == 4 and st["min_obs"] == 10
    assert st["n_boot"] == 2000 and st["boot_seed"] == 20260906 and st["inner_salt"] == "isic2017-inner|"
    assert st["stability"] == {"n_boot": 500, "seed": 20260906, "tol_iqr": 0.10, "min_recurrence": 0.60}
    assert st["discovery"] == {"beta": 0.10, "min_antecedent": 30, "min_conf": 0.90, "max_len": 4, "max_rules": 50}
    assert st["cart"] == {"max_leaf_nodes": 12, "min_samples_leaf": 30, "criterion": "gini", "random_state": 0}
    assert len(AN.TARGETS) == 23 and int(AN.IS_BOOL.sum()) == 4 and len(AN.RULE_TARGETS) == 20
    bad = copy.deepcopy(CFG)
    bad["analysis"]["transition"]["ridge"]["ties"] = "smaller_lambda"
    with pytest.raises(AN.AnalysisStop):
        AN.settings(bad)


# ------------------------------------------------------------------------------------------------ A.2 / A.3
def _planted(n: int, rng, signal: bool = True):
    A = rng.normal(size=(n, 24))
    Z = A if signal else rng.normal(size=(n, 24))                    # null: B independent of A
    B = np.full((n, 23), np.nan)
    t = AN.TIDX
    B[:, t["lesion_area_fraction"]] = 0.4 + 0.05 * Z[:, 0] + 0.005 * rng.normal(size=n)
    B[:, t["lesion_centroid_x"]] = 0.5 + 0.05 * Z[:, 1] + 0.005 * rng.normal(size=n)
    B[:, t["lesion_centroid_y"]] = 0.5 + 0.05 * Z[:, 2] + 0.005 * rng.normal(size=n)
    for k, p in enumerate(AD.PATTERNS):
        pres = (Z[:, 3 + k] + 0.3 * rng.normal(size=n)) > -0.3
        B[:, t[f"{p}_present"]] = pres
        B[:, t[f"{p}_area_in_lesion"]] = np.where(pres, 0.3 + 0.05 * Z[:, 8 + k], 0.0)
        for a, c in (("x", 12), ("y", 16)):
            B[:, t[f"{p}_centroid_{a}"]] = np.where(pres, 0.5 + 0.05 * Z[:, c + k], np.nan)
        B[:, t[f"{p}_peripheral_share"]] = np.where(pres, 0.5 + 0.05 * Z[:, 20 + k % 4], np.nan)
    groups = np.array([f"ISIC_{i // 2 * 2:07d}" if i % 7 == 0 else f"ISIC_{i:07d}" for i in range(n)])
    folds = np.array([int(g[-3:]) % 5 for g in groups])
    return A, B, groups, folds


def _crossfit(A, B, groups, folds, st):
    n = len(B)
    pr, pm = np.full((n, 23), np.nan), np.full((n, 23), np.nan)
    fitted = np.ones(23, dtype=bool)
    for f in range(5):
        fit, held = folds != f, folds == f
        tf = AN.fit_transition(A[fit], B[fit], groups[fit], st)
        pr[held], pm[held] = tf.ridge.predict(A[held]), tf.mean
        fitted &= tf.ridge.fitted
    return pr, pm, fitted


def test_rho_planted_signal_and_null_control():
    st = _st()
    rng = np.random.default_rng(5)
    A, B, g, f = _planted(300, rng)
    pr, pm, fitted = _crossfit(A, B, g, f, st)
    bs = AN.bootstrap(g, st)
    res, _ = AN.rho_analysis(pr, pm, B, g, fitted, bs, st, "mae")
    agg = res["aggregate"]
    assert agg["estimable"] and agg["families"] == ["area", "centroid", "periphery"]
    assert agg["rho"]["value"] > 0.4 and agg["rho"]["ci95"][0] > 0.2
    assert res["families"]["lesion"]["rho"]["value"] > 0.5                  # positive control, outside rho_ISIC
    assert "lesion" not in agg["families"]
    # the ratio of pooled MAEs (not a mean of fold ratios) and the group weighting
    j = AN.TIDX["pigment_network_area_in_lesion"]
    obs = np.isfinite(B[:, j])
    w = 1.0 / np.unique(g[obs], return_counts=True)[1][np.unique(g[obs], return_inverse=True)[1]]
    mr = np.sum(w * np.abs(pr[obs, j] - B[obs, j])) / w.sum()
    mm = np.sum(w * np.abs(pm[obs, j] - B[obs, j])) / w.sum()
    assert math.isclose(res["targets"]["pigment_network_area_in_lesion"]["rho"]["value"], 1 - mr / mm, rel_tol=1e-9)
    rmse, _ = AN.rho_analysis(pr, pm, B, g, fitted, bs, st, "rmse")
    assert rmse["aggregate"]["estimable"] and rmse["aggregate"]["rho"]["value"] > 0.3
    A0, B0, g0, f0 = _planted(300, np.random.default_rng(6), signal=False)
    pr0, pm0, fit0 = _crossfit(A0, B0, g0, f0, st)
    null, _ = AN.rho_analysis(pr0, pm0, B0, g0, fit0, AN.bootstrap(g0, st), st, "mae")
    assert null["aggregate"]["rho"]["value"] < 0.1                          # no recoverable geometry planted


def test_rho_ne_paths_and_ne_replicates():
    st = _st(400)
    rng = np.random.default_rng(1)
    n = 60
    g = np.array([f"ISIC_{i:07d}" for i in range(n)])
    ref = np.full((n, 23), np.nan)
    pred, base = np.zeros((n, 23)), np.zeros((n, 23))
    t = AN.TIDX
    a1, a2 = t["pigment_network_area_in_lesion"], t["streaks_area_in_lesion"]
    ref[:, a1] = rng.normal(size=n)
    pred[:, a1] = ref[:, a1] + 0.1 * rng.normal(size=n)
    ref[:15, a2] = rng.normal(size=15)                                       # 15 observed groups < 20 -> NE
    pred[:, a2] = 0.0
    c = t["pigment_network_centroid_x"]
    ref[:, c] = 0.0                                                          # baseline error 0 -> NE
    p = t["pigment_network_peripheral_share"]
    ref[:, p] = rng.normal(size=n)
    pred[:, p] = ref[:, p]
    fitted = np.ones(23, dtype=bool)
    fitted[p] = False                                                        # not fitted in every fold -> NE
    bs = AN.bootstrap(g, st)
    res, _ = AN.rho_analysis(pred, base, ref, g, fitted, bs, st)
    tg = res["targets"]
    assert tg["pigment_network_area_in_lesion"]["estimable"]
    assert not tg["streaks_area_in_lesion"]["estimable"] and "observed_groups_below_20" in tg["streaks_area_in_lesion"]["ne_reasons"]
    assert tg["pigment_network_centroid_x"]["ne_reasons"] == ["baseline_error_not_positive"]
    assert tg["pigment_network_peripheral_share"]["ne_reasons"] == ["not_fitted_in_every_fit"]
    assert tg["streaks_area_in_lesion"]["rho"] == {"value": None, "ne": True}
    # only one estimable family (area): the aggregate is NE, target-level results stay reported
    assert res["families"]["area"]["estimable"] and not res["families"]["centroid"]["estimable"]
    assert not res["aggregate"]["estimable"] and res["aggregate"]["rho"]["value"] is None
    # an NE replicate (zero baseline error in the draw) is counted; < 95 % finite -> the interval is NE
    ref2, pred2, base2 = np.full((n, 23), np.nan), np.zeros((n, 23)), np.zeros((n, 23))
    ref2[:, a1] = 0.0
    ref2[:1, a1] = 1.0                                                       # only 1 group carries baseline error
    res2, _ = AN.rho_analysis(pred2 + 0.5, base2, ref2, g, np.ones(23, bool), bs, st)
    r = res2["targets"]["pigment_network_area_in_lesion"]["rho"]
    assert r["n_ne_replicates"] > 0 and r["n_finite_replicates"] + r["n_ne_replicates"] == 400
    assert r["n_ne_replicates"] / 400 > 0.05 and r["interval_ne"] and r["ci95"] is None


def test_delta_rho_is_paired_on_common_targets():
    st = _st(300)
    A, B, g, f = _planted(300, np.random.default_rng(9))
    pr, pm, fitted = _crossfit(A, B, g, f, st)
    bs = AN.bootstrap(g, st)
    res, _ = AN.rho_analysis(pr, pm, B, g, fitted, bs, st)
    cell = {"pred": pr, "base": pm, "ref": B, "groups": g, "fitted": fitted, "res": res}
    same = AN.delta_rho(cell, dict(cell), bs, st)
    assert same["estimable"] and same["delta"]["value"] == 0.0 and same["delta"]["ci95"] == [0.0, 0.0]
    worse = dict(cell, pred=0.5 * pr + 0.5 * pm)                             # shrunk towards the baseline
    rw, _ = AN.rho_analysis(worse["pred"], pm, B, g, fitted, bs, st)
    worse["res"] = rw
    d = AN.delta_rho(cell, worse, bs, st)
    assert d["delta"]["value"] > 0 and d["delta"]["ci95"][0] > 0
    # a target estimable in one cell only leaves the comparison
    f2 = fitted.copy()
    f2[AN.TIDX["milia_like_cysts_area_in_lesion"]] = False
    r2, _ = AN.rho_analysis(pr, pm, B, g, f2, bs, st)
    d2 = AN.delta_rho(cell, dict(cell, fitted=f2, res=r2), bs, st)
    assert "milia_like_cysts_area_in_lesion" not in d2["common_targets"]
    assert "milia_like_cysts_area_in_lesion" in d["common_targets"]


def test_frozen_transition_reproduces_the_ridge_prediction(tmp_path):
    st = _st()
    A, B, g, _ = _planted(120, np.random.default_rng(2))
    tf = AN.fit_transition(A, B, g, st)
    fr = AN.FrozenTransition.of(tf)
    (tmp_path / "t.npz").write_bytes(fr.to_bytes())
    back = AN.FrozenTransition.from_file(tmp_path / "t.npz")
    assert np.allclose(back.predict(A), tf.ridge.predict(A), equal_nan=True)
    assert tf.ridge.oof.shape == B.shape and np.isfinite(tf.ridge.oof[:, AN.TIDX["lesion_area_fraction"]]).all()


# ------------------------------------------------------------------------------------------------ A.4 decoders
def test_decoders_planted_and_ne():
    st = _st()
    rng = np.random.default_rng(3)
    ref = (rng.uniform(size=(200, 4)) < 0.4).astype(float)
    scores = ref + 0.2 * rng.normal(size=(200, 4))
    ref[:, 2] = 0.0                                                          # one class only -> NE
    scores[:, 3] = np.nan                                                    # not fitted -> NE
    dec = AN.fit_decoders(scores, ref, st)
    pn = dec["pigment_network_present"]
    assert pn["fitted"] and 0.2 < pn["theta"] < 0.8 and pn["details"]["k_band"] == 40
    assert not dec["streaks_present"]["fitted"] and not dec["milia_like_cysts_present"]["fitted"]
    states = AN.decoder_states(scores, dec)
    assert set(np.unique(states[:, 0])) <= {-1, 0, 1} and (states[:, 2] == -1).all() and (states[:, 3] == -1).all()
    assert np.mean(states[:, 0] == -1) == pytest.approx(0.2, abs=0.01)      # the central 20 % band


# ------------------------------------------------------------------------------------------------ section 9 record
def test_decision_record_is_written_once_and_binds_the_decision(tmp_path):
    dsha = AN.load_decisions()[1]
    rec = AN.decision_record({"cell": "c", "fit": "0"}, {"Y_melanoma": 2.0, "Y_seborrheic_keratosis": 1.5}, 0.4,
                             {"calibration_json_sha256": "a" * 64}, analysis_decisions_sha256=dsha)
    assert rec["analysis_decisions_sha256"] == dsha                             # M3: the record binds the payload
    with pytest.raises(AN.DecisionRecordError, match="analysis decisions"):
        AN.decision_record({}, {"Y_melanoma": 2.0, "Y_seborrheic_keratosis": 1.5}, 0.4, {},
                           analysis_decisions_sha256="")
    f = tmp_path / "decision_record.json"
    sha = AN.write_decision_record(f, rec)
    assert AN.write_decision_record(f, copy.deepcopy(rec)) == sha               # identical: kept
    for key, val in (("T0", 2.5), ("t_model", 0.41), ("analysis_decisions_sha256", "e" * 64)):
        changed = dict(rec, **{key: val})
        with pytest.raises(AN.DecisionRecordError, match="never re-derived"):
            AN.write_decision_record(f, changed)
    assert AN.load_decision_record(f, sha)["T0"] == 2.0
    with pytest.raises(AN.DecisionRecordError):
        AN.load_decision_record(f, "0" * 64)
    L0 = np.array([-2.0, 0.0, -0.5, 3.0])
    assert AN.decide(L0, rec).tolist() == [0, 1, 1, 1]                       # sigmoid(L0 / T0) >= t_model
    with pytest.raises(AN.DecisionRecordError):
        AN.decide(L0, rec, T0=1.0)
    with pytest.raises(AN.DecisionRecordError):
        AN.decide(L0, rec, t_model=0.5)
    with pytest.raises(AN.DecisionRecordError):
        AN.decision_record({}, {"Y_melanoma": 0.0, "Y_seborrheic_keratosis": 1.0}, 0.5, {},
                           analysis_decisions_sha256=dsha)


# ------------------------------------------------------------------------------------------------ M3 payload
def test_analysis_decisions_payload_matches_the_code_and_refuses_changes(tmp_path):
    doc, sha = AN.load_decisions()
    assert sha == AN.sha256_bytes(AN.DECISIONS_FILE.read_bytes()) and AN.settings(CFG)["analysis_decisions_sha256"] == sha
    assert doc["schema"] == "isic2017.analysis_decisions/1" and set(doc["decisions"]) == {f"A{i}" for i in range(1, 15)}
    assert doc["sources"]["review"]["sha256"] == "e2bf75d302ea5d7b0fd955c95e3956c21ccc19c71dc8ee439bbec2ff0ac520ea"
    assert doc["sources"]["rulings"]["file"].startswith("requests/20261119-103730Z_")
    v = doc["decisions"]
    assert v["A1"]["values"]["rule_attributes"] == list(AN.RULE_TARGETS)
    assert v["A5"]["values"]["mass_share_comparator"] == {"centre_cells": AN.CENTRE_CELLS, "grid_sizes": [16, 4]}
    assert doc["version"] == AN.DECISIONS_VERSION == 2                        # fix-check R-M3
    assert v["A5"]["values"]["pointing_comparator"] == AN.POINTING_COMPARATOR
    assert AN.POINTING_COMPARATOR["mask"] == "full_resolution_lesion_or_r_p"
    assert AN.POINTING_COMPARATOR["from_coverage_grid"] is False
    assert doc["sources"]["fixcheck"]["sha256"].startswith("43dc3634")
    assert v["A7"]["values"]["reporting_sd_pooling"] == AN.REPORTING_SD_POOLING
    a10 = v["A10"]["values"]
    assert a10["criterion2_min_lower"] == AN.CRITERION2_MIN_LOWER == 0.70
    assert a10["qualified_min_matched"] == AN.TIER_MIN_MATCHED and a10["qualified_min_wilson_lower"] == AN.TIER_MIN_LOWER
    assert a10["qualified_label"] == AN.QUALIFIED_LABEL == "descriptive; validation reused; not certification"
    assert a10["criterion2_source_sha256"].startswith("e747b67d")
    raw = AN.DECISIONS_FILE.read_bytes()
    for old, new, match in ((b"centre_cells: 2", b"centre_cells: 4", "A5"),
                            (b"reporting_sd_pooling: mean_of_fold_fit_sd_ddof0", b"reporting_sd_pooling: pooled", "A7"),
                            (b"qualified_min_matched: 30", b"qualified_min_matched: 20", "A10"),
                            (b"zero_mass_pointing: ne", b"zero_mass_pointing: miss", "A6"),
                            (b"hit: centre_pixel_in_region_mask", b"hit: region_coverage_of_point_cell_gt_0", "A5"),
                            (b"version: 2", b"version: 1", "version"),
                            (b"schema: isic2017.analysis_decisions/1", b"schema: other", "schema")):
        assert old in raw
        f = tmp_path / "d.yaml"
        f.write_bytes(raw.replace(old, new))
        with pytest.raises(AN.AnalysisStop, match=match):
            AN.load_decisions(f)
    with pytest.raises(AN.AnalysisStop, match="missing"):
        AN.load_decisions(tmp_path / "absent.yaml")


# ------------------------------------------------------------------------------------------------ A.5 rules
def test_anchor_rows_one_per_group_smallest_salted_hash():
    import hashlib
    ids = np.array([f"ISIC_{i:07d}" for i in range(6)])
    groups = np.array(["a", "a", "b", "b", "b", "c"])
    rows = np.array([True, True, True, True, True, False])
    got = AN.anchor_rows(ids, groups, rows, "isic2017-anchor|")
    key = {i: hashlib.sha256(("isic2017-anchor|" + ids[i]).encode()).hexdigest() for i in range(6)}
    assert got.tolist() == sorted([min((0, 1), key=key.get), min((2, 3, 4), key=key.get)])


def test_rules_planted_signal_tiers_default_and_order():
    st = _st(stab=30)
    rng = np.random.default_rng(4)
    n = 400
    vals = rng.uniform(size=(n, len(AN.RULE_TARGETS)))
    x = vals[:, AN.RULE_TARGETS.index("pigment_network_area_in_lesion")]
    d = (x > 0.5).astype(int)
    groups = np.array([f"ISIC_{i:07d}" for i in range(n)])
    dec = {t: {"fitted": False} for t in AN.PRESENCE}
    dec["pigment_network_present"] = {"fitted": True, "theta": 0.5, "delta": 0.1}
    book = AN.fit_rulebook(vals, d, groups, dec, st, "f" * 64)
    names = [a["name"] for a in book["attributes"]]
    assert "pigment_network_area_in_lesion" in names and "pigment_network_present" in names
    dropped = {x["name"]: x for x in book["dropped_attributes"]}           # A1-A3: explicit list, dropped + reasons
    assert book["rule_attributes"] == list(AN.RULE_TARGETS) and set(names) | set(dropped) == set(AN.RULE_TARGETS)
    assert not set(names) & set(dropped) and dropped["streaks_present"]["reason"].startswith("decoder NE")
    assert all(x["reason"] for x in dropped.values())
    cut = book["attributes"][names.index("pigment_network_area_in_lesion")]["cuts"]
    assert any(abs(c - 0.5) < 0.05 for c in cut)
    assert {r["consequent"] for r in book["rules"]} == {0, 1} and book["decision_record_sha256"] == "f" * 64
    Sm = AN.symbols(book, vals)
    bdec, fired = AN.apply_rulebook(book, Sm)
    assert np.mean(bdec == d) > 0.95 and (fired >= 0).mean() > 0.9
    assert len(AN.rulebook_sha256(book)) == 64
    # fold gate tiers (A.5): 28/30 -> CERTIFIED (0.787), 26/30 -> UNCERTIFIED (0.703), fewer than 30 -> PROVISIONAL
    assert AN.tier_of(30, 28)[0] == AN.CERTIFIED and AN.tier_of(30, 26)[0] == AN.UNCERTIFIED
    assert AN.tier_of(29, 29)[0] == AN.PROVISIONAL and AN.tier_of(0, 0)[0] == AN.PROVISIONAL
    gate = AN.rule_agreement(book, Sm, d, label_tiers=True)
    assert gate[-1]["rule"] == "default" and all("tier" in g for g in gate)
    desc = AN.rule_agreement(book, Sm, d, label_tiers=False)
    assert "CERTIFIED" not in json.dumps(desc) and all("tier" not in g for g in desc)
    # first-match order and the default rule; ties of the default go to negative
    hand = {"rules": [{"antecedents": [[0, "a", 1]], "consequent": 1, "rule_id": "r0"},
                      {"antecedents": [[1, "b", 1]], "consequent": 0, "rule_id": "r1"}], "default": {"consequent": 0}}
    dd, ff = AN.apply_rulebook(hand, np.array([[1, 1], [0, 1], [0, 0], [-1, 1]]))
    assert dd.tolist() == [1, 0, 0, 0] and ff.tolist() == [0, 1, -1, 1]
    assert AN._majority(np.array([0, 1])) == 0 and AN._majority(np.array([], int)) == 0
    # no informative attribute: a default-only rulebook
    flat = AN.fit_rulebook(np.zeros((n, len(AN.RULE_TARGETS))), d, groups, {t: {"fitted": False} for t in AN.PRESENCE},
                           st, "f" * 64)
    assert flat["rules"] == [] and flat["default"]["consequent"] == AN._majority(d)


def test_baselines_one_r_ties_and_cart():
    st = _st()
    d = np.array([0, 1] * 40)
    Sm = np.stack([d, d, np.zeros(80, int)], axis=1)                        # two equally good attributes
    base = AN.fit_baselines(Sm, d, st)
    assert base["one_r"]["attribute"] == 0 and base["one_r"]["train_accuracy"] == 1.0
    pr = AN.predict_baselines(base, np.array([[1, 0, 0], [0, 1, 0], [5, 5, 5]]))
    assert pr["one_r"].tolist() == [1, 0, base["majority"]] and base["majority"] == 0
    assert pr["cart"].shape == (3,) and base["cart"].get_n_leaves() <= 12
    none = AN.fit_baselines(np.zeros((10, 0), int), np.ones(10, int), st)
    assert none["cart"] is None and none["one_r"] is None and none["majority"] == 1
    zero = AN.predict_baselines(base, np.zeros((0, 3), int))                # M4: zero rows never reach CART
    assert all(v.shape == (0,) for v in zero.values())


# ------------------------------------------------------------------------------------------------ A.6 localisation
def test_localisation_metrics_exact_and_ne():
    cov = np.zeros((1, 64, 64))
    cov[0, :16, :16] = 1.0                                                   # top-left quarter of the canvas
    c4 = AN.block_mean(cov, 4)
    assert c4[0, 0, 0] == 1.0 and c4.sum() == 1.0 and AN.block_mean(cov, 16)[0, :4, :4].min() == 1.0
    m = np.zeros((3, 4, 4))
    m[0, 0, 0], m[0, 3, 3] = 3.0, 1.0                                        # 75 % on the region
    m[1] = -1.0                                                              # no positive mass -> NE
    m[2, 0, 1] = m[2, 0, 0] = 2.0                                            # tie: lowest row-major index (0, 0)
    cv = np.repeat(c4, 3, axis=0)
    ms, pt = AN.mass_share(m, cv), AN.pointing(m, cv)
    assert ms[0] == 0.75 and math.isnan(ms[1]) and pt[0] == 1.0 and math.isnan(pt[1]) and pt[2] == 1.0
    cen, uni = AN.baseline_map("centre", 4, 1), AN.baseline_map("uniform", 4, 1)
    assert cen[0, 1:3, 1:3].sum() == 4 and cen.sum() == 4 and AN.mass_share(uni, c4)[0] == 1 / 16
    assert AN.mass_share(cen, c4)[0] == 0.0 and AN.pointing(uni, c4)[0] == 1.0      # argmax tie -> cell (0, 0)
    with pytest.raises(ValueError):
        AN.block_mean(np.zeros((1, 64, 64)), 5)
    assert AN.pointing(np.zeros((0, 4, 4)), np.zeros((0, 4, 4))).shape == (0,)      # M4: zero rows


def test_centre_hits_are_checked_and_never_come_from_coverage():
    """A5 (R-M3): the comparator consumes the cached full-resolution hits as given (n, 5) 0/1; anything else stops.
    The cache-side convention and its controls are in test_isic2017_inc3_fixcheck.py."""
    h = np.array([[1, 0, 1, 0, 0], [0, 0, 0, 0, 0]], dtype=np.uint8)
    assert AN.check_centre_hits(h, 2).dtype == np.float64 and AN.CENTRE_HIT_COLUMNS == ("lesion", *AD.PATTERNS)
    for bad, n in ((h[:, :4], 2), (h, 3), (h * 2, 2)):
        with pytest.raises(AN.AnalysisStop):
            AN.check_centre_hits(bad, n)
    assert not hasattr(AN, "centre_points64") and not hasattr(AN, "centre_point_hits")


def test_localisation_block_regions_and_randomisation():
    st = _st(100)
    n = 40
    g = np.array([f"ISIC_{i:07d}" for i in range(n)])
    bs = AN.bootstrap(g, st)
    les = np.zeros((n, 64, 64))
    les[:, 16:48, 16:48] = 1.0
    pat = np.zeros((n, 4, 64, 64))
    pat[:, 0, 16:32, 16:32] = 1.0
    present = np.zeros((n, 4))
    present[:20, 0] = 1
    maps = np.zeros((n, 16, 16))
    maps[:, 4:8, 4:8] = 1.0                                                  # all mass on the pattern region
    maps[0] = 0.0                                                            # one zero-mass map
    maps[1] = np.nan                                                         # one image without a map
    centre = np.zeros((n, 5), dtype=np.uint8)                               # A5: full-resolution centre hits
    centre[:, 0] = 1                                                         # the centre point is in the lesion
    centre[:5, 1] = 1                                                        # ... and in R_p of 5 images
    out = AN.localisation(maps, les, pat, present, bs, centre)
    assert out["n_maps"] == 39 and out["lesion"]["n_zero_positive_mass_ne"] == 1
    assert out["lesion"]["mass_share"]["value"] == 1.0 and out["lesion"]["mass_share"]["n_rows"] == 38
    assert out["lesion"]["pointing"]["n_ne"] == 1 and out["lesion"]["pointing"]["n_rows"] == 38    # A6
    assert out["pigment_network"]["n_images"] == 19 and out["pigment_network"]["mass_share"]["value"] == 1.0
    assert out["streaks"]["mass_share"] == {"value": None, "ne": True, "n_rows": 0, "n_ne": 0}
    assert out["lesion"]["uniform_baseline"]["mass_share"]["value"] == pytest.approx(0.25)
    cb = out["lesion"]["centre_baseline"]                                   # A5: the cached lesion hits
    assert cb["pointing"]["value"] == 1.0 and cb["pointing"]["n_ne"] == 0
    assert cb["pointing_source"] == "full_resolution_mask_centre_pixel" and "pointing_grid" not in cb
    assert cb["mass_share"]["value"] == 1.0 and cb["mass_share_grid"] == 16
    pn = out["pigment_network"]["centre_baseline"]["pointing"]               # rows 0, 2-19 (present, with a map)
    assert pn["n_rows"] == 19 and pn["value"] == pytest.approx(4 / 19)      # hits on rows 0, 2, 3, 4 only
    with pytest.raises(AN.AnalysisStop):
        AN.localisation(maps, les, pat, present, bs, np.full((n, 2), 32))   # the old (row, col) cell form
    rnd = AN.randomisation_change(np.where(np.isnan(maps), 0.0, maps) + 0.0, {"head": np.ones((n, 16, 16))}, les,
                                  pat, present, bs)
    rl = rnd["head"]["lesion"]
    assert rl["mass_share"]["value"] == pytest.approx(0.25 - 1.0) and rl["mass_share"]["n_ne"] == 2   # rows 0, 1
    assert rl["pointing"]["n_ne"] == 2 and rl["n_images"] == n
    part = {"head": np.where(np.arange(n)[:, None, None] < 10, 1.0, np.nan) * np.ones((n, 16, 16))}
    assert AN.randomisation_change(maps, part, les, pat, present, bs)["head"]["lesion"]["n_images"] == 9
    grid = np.zeros((n, 4, 4))
    grid[:, 1, 1] = 1.0
    gm = AN.grid_minus_gradcam(grid, np.ones((n, 16, 16)), les, pat, present, bs)
    assert gm["lesion"]["mass_share"]["value"] == pytest.approx(1.0 - 0.25)
    assert gm["lesion"]["pointing"]["value"] == pytest.approx(1.0 - 0.0) and gm["lesion"]["pointing"]["n_ne"] == 0


# ------------------------------------------------------------------------------------------------ A.7 classification
def test_classification_metrics_and_degenerate_sets():
    st = _st(100)
    rng = np.random.default_rng(8)
    n = 120
    g = np.array([f"ISIC_{i:07d}" for i in range(n)])
    Y = np.stack([rng.uniform(size=n) < 0.3, rng.uniform(size=n) < 0.2], axis=1).astype(float)
    P = np.clip(0.6 * Y + 0.2 * rng.uniform(size=(n, 2)), 0, 1)
    out = AN.classification(P, Y, np.full(n, 0.5), AN.bootstrap(g, st), st)
    h0 = out["Y_melanoma"]
    assert h0["auroc"]["value"] == 1.0 and h0["sensitivity"]["value"] == 1.0 and h0["specificity"]["value"] == 1.0
    assert set(h0) >= {"ap", "brier", "ece_equal_mass", "calibration_intercept", "calibration_slope"}
    one = AN.classification(P, np.zeros((n, 2)), np.full(n, 0.5), AN.bootstrap(g, st), st)
    assert one["Y_melanoma"]["auroc"]["value"] is None and one["Y_melanoma"]["brier"]["value"] is None
    with pytest.raises(AN.AnalysisStop):
        AN.calibrate_variant(np.zeros((n, 2)), np.zeros((n, 2)), T.fit_temperature, T.max_f1_threshold)
    cal = AN.calibrate_variant(3 * (2 * Y - 1), Y, T.fit_temperature, T.max_f1_threshold)
    assert set(cal["temperatures"]) == set(AD.HEADS) and 0 < cal["t_model"] <= 1


def test_presence_decoding_and_pinv_comparator():
    st = _st(100)
    A, B, g, f = _planted(200, np.random.default_rng(11))
    pr, pm, fitted = _crossfit(A, B, g, f, st)
    bs = AN.bootstrap(g, st)
    pd_ = AN.presence_decoding(pr, B, bs)
    assert pd_["pigment_network_present"]["auroc"]["value"] > 0.8
    assert 0 <= pd_["pigment_network_present"]["brier"]["value"] < 0.25
    res, _ = AN.rho_analysis(pr, pm, B, g, fitted, bs, st)
    pp = np.full_like(pr, np.nan)
    for k in range(5):
        fit, held = f != k, f == k
        tf = AN.fit_transition(A[fit], B[fit], g[fit], st)
        pp[held] = tf.pinv(A[held])
    pc = AN.pinv_comparator(pp, pm, B, bs, AN.estimable_targets(res))
    assert set(pc) == AN.estimable_targets(res) and all(v["mae_pinv"] is not None for v in pc.values())


# ------------------------------------------------------------------------------------------------ the step
@pytest.fixture(scope="module")
def tiny():
    mp = pytest.MonkeyPatch()
    mp.setattr(T, "build_isic_cell", ST.tiny_builder)
    yield
    mp.undo()


@pytest.fixture(scope="module")
def study(tmp_path_factory, tiny):
    return ST.make_study(tmp_path_factory.mktemp("inc3a"))


def _sealed_paths(tmp: Path) -> list[str]:
    return [str(tmp / "extracted" / "validation"), str(tmp / "extracted" / "test"), str(tmp / "raw"),
            str(tmp / "cache" / "validation_"), str(tmp / "cache" / "test_"), str(tmp / "cache" / "CACHE_RECEIPT_validation"),
            str(tmp / "cache" / "CACHE_RECEIPT_test")]


def test_analyze_train_step_on_a_synthetic_study(study, monkeypatch):
    tmp = study["tmp"]
    args = ["--config", str(study["cfg_path"]), "--run-config", str(study["run_path"]), "--fit-device", "cpu"]
    opened, sealed = [], _sealed_paths(tmp)
    real_open, real_io_open = builtins.open, io.open

    def spy(f, *a, **k):
        opened.append(str(f))
        return real_open(f, *a, **k)

    def spy_io(f, *a, **k):
        opened.append(str(f))
        return real_io_open(f, *a, **k)
    calls, books, real_fit, real_book = [], [], AN.fit_transition, AN.fit_rulebook
    rec_root = tmp / "artifacts" / "analysis"
    dsha = AN.load_decisions()[1]

    def bound_records() -> int:                     # every record so far binds the analysis decisions payload (M3)
        recs = list(rec_root.rglob("decision_record.json"))
        assert all(json.loads(r.read_bytes())["analysis_decisions_sha256"] == dsha for r in recs)
        return len(recs)

    def fit_spy(*a, **k):                                                    # the record precedes every transition
        calls.append(1)
        assert bound_records() >= len(calls)
        return real_fit(*a, **k)

    def book_spy(*a, **k):                           # ... and every rulebook, which names that record's SHA-256
        books.append(1)
        assert bound_records() >= len(books)
        shas = {AN.sha256_bytes(r.read_bytes()) for r in rec_root.rglob("decision_record.json")}
        assert a[-1] in shas
        return real_book(*a, **k)
    monkeypatch.setattr(AN, "fit_transition", fit_spy)
    monkeypatch.setattr(AN, "fit_rulebook", book_spy)
    monkeypatch.setattr(builtins, "open", spy)
    monkeypatch.setattr(io, "open", spy_io)
    assert AT.main(args) == 0
    monkeypatch.setattr(builtins, "open", real_open)
    monkeypatch.setattr(io, "open", real_io_open)
    assert len(calls) == 20 and len(books) == 20
    touched = [p for p in opened if any(Path(p).as_posix().startswith(Path(s).as_posix()) for s in sealed)]
    assert not touched, touched                                              # no validation or test file
    res = tmp / "results" / "train_analysis"
    rec = json.loads((res / AT.RECEIPT).read_text())
    assert set(rec["outputs"]) == {f"{c}.json" for c in T.CELL_IDS} | {"factorial.json"}
    assert all(len(v) == 5 for v in rec["fold_complete_receipts_sha256"].values())
    assert rec["analysis_decisions_sha256"] == dsha == rec["settings"]["analysis_decisions_sha256"]
    out = json.loads((res / "rn50_grid.json").read_text())
    assert {"rho_mae", "rho_rmse", "presence_decoding", "classification", "rules", "localisation"} <= set(out)
    assert "grid" in out["localisation"] and "grid" not in json.loads((res / "rn50_gap.json").read_text())["localisation"]
    assert len(out["folds"]) == 5 and all(f["rulebook"]["default"]["consequent"] in (0, 1) for f in out["folds"])
    fac = json.loads((res / "factorial.json").read_text())["contrasts"]
    assert set(fac) == {"convnext_tiny", "resnet50"} and fac["convnext_tiny"]["primary"]
    for f in res.glob("*.json"):                                             # aggregates only
        text = f.read_text()
        assert "ISIC_" not in text, f.name
        assert all(len(v) < len(study["train_ids"]) for _, v in ST.walk_numbers(json.loads(text))), f.name
    # a rerun keeps identical decision records; a changed record (T0) is refused
    monkeypatch.setattr(AN, "fit_transition", real_fit)
    monkeypatch.setattr(AN, "fit_rulebook", real_book)
    assert AT.main(args + ["--cells", "rn50_gap"]) == 0
    f0 = rec_root / "rn50_gap" / "fold0" / "decision_record.json"
    r = json.loads(f0.read_text())
    r["T0"] = r["T0"] * 1.5
    f0.write_bytes(AN.canonical_json(r))
    with pytest.raises(AN.DecisionRecordError):
        AT.main(args + ["--cells", "rn50_gap"])


def test_analyze_train_refuses_an_unverified_fold(study, tmp_path):
    """A changed fold output (or the fits of another configuration) is refused before any analysis is written."""
    tmp = study["tmp"]
    args = ["--config", str(study["cfg_path"]), "--run-config", str(study["run_path"]), "--fit-device", "cpu",
            "--cells", "rn50_grid"]
    out = tmp / "results" / "train_analysis" / "rn50_grid.json"
    before = out.read_bytes() if out.exists() else None
    a = tmp / "artifacts" / "rn50_grid" / "fold3" / "A.npy"
    orig = a.read_bytes()
    try:
        a.write_bytes(orig[:-8] + bytes(8))
        with pytest.raises(RuntimeError, match="fold 3"):
            AT.main(args)
    finally:
        a.write_bytes(orig)
    assert (out.read_bytes() if out.exists() else None) == before
    cfg = copy.deepcopy(study["cfg"])
    cfg["paths"]["results"] = str(tmp_path / "res")                         # another config: other fit identities
    cp, _ = ST.write_cfg(tmp_path / "c", cfg, study["run_path"])
    with pytest.raises(RuntimeError, match="another run identity"):
        AT.main(["--config", str(cp), *args[2:]])
    assert not (tmp_path / "res" / "train_analysis").exists()


def test_bootstrap_alias_and_interval_helper():
    reps = np.r_[np.full(96, 0.5), np.full(4, np.nan)]
    iv = AN.interval(0.5, reps)
    assert iv["ci95"] == [0.5, 0.5] and iv["n_ne_replicates"] == 4 and not iv["interval_ne"]
    iv2 = AN.interval(0.5, np.r_[np.full(94, 0.5), np.full(6, np.nan)])
    assert iv2["interval_ne"] and iv2["ci95"] is None
    assert AN.bootstrap(np.array(["a", "b"]), _st(10)).n_boot == 10 and EV.GroupBootstrap is EV.PatientBootstrap
