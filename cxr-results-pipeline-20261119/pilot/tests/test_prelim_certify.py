"""Synthetic checks of the C6 certification arithmetic (G3 design R5 6.1, 6.2): first-match counts, E29 tiers, E34
labels, totals, routes and denominators, the conflict-encounter rate and the patient-cluster bootstrap. Hand-computed
synthetic cases only."""
import sys
from pathlib import Path

import numpy as np
import pytest

PILOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PILOT))
sys.path.insert(0, str(PILOT.parent / "src"))
from cxr_pilot import prelim_certify as PC
from cxr_pilot import prelim_schema as SCHEMA


def case():
    n = 40
    masks = np.zeros((2, n), dtype=bool)
    masks[0, 0:12] = True            # rule 1 => 1
    masks[1, 5:35] = True            # rule 2 => 0 (also fires on rows 5-11: later conflict)
    d = np.zeros(n, dtype=int)
    d[0:11] = 1
    d[20] = 1
    return masks, [1, 0, 0], d, [f"padchest_gr/P{i}" for i in range(n)]


def test_hand_computed_case():
    masks, cons, d, clusters = case()
    out = PC.certify_valsel(masks, cons, d, clusters, n_boot=200)
    r1, r2 = out["rules"]
    assert (r1["matched"], r1["correct"], r1["tier"]) == (12, 11, "PROVISIONAL")
    assert (r2["matched"], r2["correct"], r2["tier"]) == (23, 22, "PROVISIONAL")
    dflt = out["default_rule"]
    assert (dflt["matched"], dflt["correct"], dflt["tier"], dflt["is_default"]) == (5, 5, "UNCERTIFIED", True)
    assert out["tier_counts_nondefault"] == {"CERTIFIED": 0, "PROVISIONAL": 2, "UNCERTIFIED": 0}
    assert out["certified_rules_by_class_all"] == {"positive": 0, "negative": 0}
    routes = out["routes"]
    assert routes["certified"]["n"] == 0 and routes["certified"]["ne_reason"] == "EMPTY_ROUTE"
    assert routes["certified"]["fidelity"] is None and routes["certified"]["coverage"] == 0.0
    assert (routes["provisional"]["n"], routes["provisional"]["agree"]) == (35, 33)
    assert (routes["default"]["n"], routes["default"]["agree"]) == (5, 5)
    ov = routes["overall"]
    assert (ov["n"], ov["agree"], ov["n_d1"], ov["agree_d1"], ov["n_d0"], ov["agree_d0"]) == (40, 38, 12, 11, 28, 27)
    assert ov["balanced_fidelity"] == pytest.approx((11 / 12 + 27 / 28) / 2)
    assert routes["provisional"]["faithful_coverage"] == pytest.approx(33 / 40)
    assert sum(routes[r]["n"] for r in PC.ROUTES) == 40
    assert out["conflict_encounter_count"] == 7 and out["conflict_encounter_rate"] == pytest.approx(7 / 40)
    lo, hi = ov["fidelity_ci95"]
    assert lo <= ov["fidelity"] <= hi
    assert routes["default"]["balanced_fidelity"] is None and routes["default"]["ne_reason"] == "CLASS_ABSENT"
    SCHEMA.validate_result(out)


def test_certified_minority_and_certified_default():
    n = 56
    masks = np.zeros((1, n), dtype=bool)
    masks[0, :16] = True                    # 16/16 positive: PROVISIONAL, E34 certified_minority
    d = np.zeros(n, dtype=int)
    d[:16] = 1                              # default (=> 0) decides 40 rows, all correct: CERTIFIED
    out = PC.certify_valsel(masks, [1, 0], d, [f"p{i}" for i in range(n)], n_boot=50)
    assert out["rules"][0]["tier"] == "PROVISIONAL" and out["rules"][0]["certified_minority"] is True
    assert out["default_rule"]["tier"] == "CERTIFIED"
    assert out["certified_rules_by_class_all"] == {"positive": 0, "negative": 1}     # a CERTIFIED default counts
    assert out["routes"]["certified"]["n"] == 0                                    # but not certified coverage
    assert out["n_certified_minority_all"] == 1


def test_zero_support_rule_and_bootstrap_determinism():
    masks, _cons, d, clusters = case()
    masks = np.vstack([masks[:1], np.zeros((1, 40), dtype=bool), masks[1:]])
    out1 = PC.certify_valsel(masks, [1, 1, 0, 0], d, clusters, n_boot=100)
    out2 = PC.certify_valsel(masks, [1, 1, 0, 0], d, clusters, n_boot=100)
    assert out1 == out2
    z = out1["rules"][1]
    assert (z["matched"], z["ne_reason"], z["tier"], z["precision"]) == (0, "ZERO_SUPPORT", "UNCERTIFIED", None)
    assert out1["n_rules_zero_matched"] == 1
    assert {"quantity": "rule_2_precision", "reason": "ZERO_SUPPORT"} in out1["not_estimable"]


def test_inconsistent_input_refused():
    masks, cons, d, clusters = case()
    with pytest.raises(PC.CertifyError):
        PC.certify_valsel(masks, cons[:-1], d, clusters)
    with pytest.raises(PC.CertifyError):
        PC.certify_valsel(masks, cons, d, clusters[:-1])
    with pytest.raises(PC.CertifyError):
        PC.certify_valsel(masks, cons, d * 2, clusters)


# ----------------------------------------------------------------------------------------------- s17 entry (R5 10.1)
FEATURE = "box_union_fraction"


def _genuine_body(n_train=200):
    """A frozen-file excerpt with a genuine non-default rule (src Rulebook, cross_validated_certification and
    fit_baselines on a synthetic train frame)."""
    import json

    import pandas as pd
    import yaml

    from cxr_audit.semtra.baselines import fit_baselines
    from cxr_audit.semtra.production_rules import (
        Predicate,
        Rule,
        Rulebook,
        RulePolicy,
        cross_validated_certification,
        render_json,
    )

    rules_cfg = yaml.safe_load((PILOT.parent / "configs/v4/rules.yaml").read_text(encoding="utf-8"))
    pol = RulePolicy.from_config(rules_cfg)
    pred = Predicate(FEATURE, ">", 0.3)
    rb = Rulebook("Y_pcgr_core", "d_model", (Rule((pred,), 1, "L1"), Rule((), 0, None, True)),
                  {0: "negative", 1: "positive"}, pol, ({"step": 1, "matched": 140, "correct": 130, "precision": 0.93,
                                                        "wilson_lb": 0.88, "wilson_ub": 0.96}, {"step": 2}),
                  n_train, ())
    rng = np.random.default_rng(5)
    x = rng.random(n_train)
    y = ((x > 0.3) ^ (rng.random(n_train) < 0.05)).astype(int)
    data = pd.DataFrame({FEATURE: x})
    cv = cross_validated_certification(rb, {j: rb for j in range(5)},
                                       {j: data.iloc[j::5].reset_index(drop=True) for j in range(5)},
                                       {j: y[j::5] for j in range(5)})
    bl = fit_baselines(data, y, {FEATURE: (pred, Predicate(FEATURE, "<=", 0.3))}, config=rules_cfg["baselines"],
                       policy=pol)
    body = {"cell": "cnxt_grid", "head": "Y_pcgr_core", "rulebook": json.loads(render_json(rb)),
            "cross_validated": json.loads(json.dumps(cv)), "baselines": {k: v.to_dict() for k, v in bl.items()}}
    return body, rules_cfg


def test_certify_cell_with_a_genuine_rule():
    import pandas as pd

    body, rules_cfg = _genuine_body()
    rng = np.random.default_rng(9)
    n = 120
    x = rng.random(n)
    frame = pd.DataFrame({FEATURE: x})
    d = (x > 0.3).astype(int)
    d[:3] = 1 - d[:3]
    receipt = {"n_select_studies": 130, "n_select_patients": n, "n_select_images": 130, "n_qc_excluded_select": 4}
    flags = [(FEATURE,) if i % 10 == 0 else () for i in range(n)]
    out = PC.certify_cell(body=body, frozen_sha256="f" * 64, receipt=receipt, receipt_sha256="e" * 64,
                          code_commit="a" * 40, frame=frame, d_model=d, clusters=[f"p{i}" for i in range(n)],
                          flags=flags, rules_cfg=rules_cfg, n_boot=50)
    rule = out["rules"][0]
    m = int((x > 0.3).sum())
    assert rule["valsel"]["matched"] == m and rule["ladder_level"] == "L1" and rule["consequent"] == 1
    assert rule["cross_validated"]["recurrence"] == 5 and rule["discovery"]["matched"] == 140
    assert rule["tier"] == "CERTIFIED" and out["routes"]["certified"]["n"] == m
    assert out["default_rule"]["valsel"]["matched"] == n - m and out["N"] == n
    assert out["unstable_estimate_by_route"]["overall"] == {"n": n, "n_flagged": 12, "by_feature": {FEATURE: 12}}
    assert out["unstable_estimate_by_route"]["certified"]["n"] == m
    assert out["baselines"]["majority"]["status"] == "OK" and set(out["baselines"]) == {"cart", "one_r", "majority"}
    assert out["n_qc_excluded"] == 4 and out["tier_word"] == PC.TIER_WORD
    SCHEMA.validate_result(out)


def test_ensemble_and_per_fold_diagnostic():
    import pandas as pd

    from cxr_audit.semtra.production_rules import RulePolicy

    body, rules_cfg = _genuine_body()
    x = np.linspace(0, 1, 50)
    frames = [pd.DataFrame({FEATURE: x + 0.01 * k}) for k in range(5)]
    d = (x > 0.3).astype(int)
    ens = PC.ensemble_sensitivity(body["rulebook"], frames[0], d, [f"p{i}" for i in range(50)],
                                  RulePolicy.from_config(rules_cfg), n_boot=20)
    assert ens["N"] == 50 and ens["routes"]["overall"]["agree"] == 50
    per = PC.per_fold_diagnostic(body["rulebook"], frames, [d] * 5)
    assert per["fidelity_max"] == 1.0 and per["fidelity_min"] < 1.0 and len(per["folds"]) == 5
