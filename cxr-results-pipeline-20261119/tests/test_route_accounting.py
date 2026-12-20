"""v4 route accounting, reason codes and the no-reference-at-inference bundle check (SPECIFICATION.md 4.0.0 §11.9,
§12.3; ``registry/reason_codes.yaml``). Hand-built synthetic rulebooks and bundles only; never cohort results.
"""
from __future__ import annotations

import json
import math

import pytest
from conftest import REPO, SEED_SYNTHETIC, require_module

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
routes = require_module("cxr_audit.semtra.routes")
pr = require_module("cxr_audit.semtra.production_rules")
P, R = pr.Predicate, pr.Rule

RULES = (
    R((P("b", "==", "present"),), 1, "L1"),
    R((P("a", ">", 0.0),), 0, "L2"),
    R((P("a", "<=", 0.0), P("b", "==", "absent")), 0, "L1"),
    R((), 0, None, is_default=True),
)
TIERS = ("CERTIFIED", "PROVISIONAL", "UNCERTIFIED", "UNCERTIFIED")
CASES = [
    {"a": 0.5, "b": "present"},      # r1 certified; r2 would also fire with the other consequent: CE
    {"a": 0.5, "b": "absent"},       # r2 provisional
    {"a": -1.0, "b": "absent"},      # r3 uncertified
    {"a": -1.0, "b": "uncertain"},   # default; r3 a near miss (b fails)
    {"a": math.nan, "b": "absent"},  # default; r2 and r3 blocked by the unavailable a; r3 a near miss
    {"a": None, "b": "present"},     # r1 certified; a is never needed
]


def rulebook(rules=RULES, tiers=TIERS, matched=(40, 35, 30, 20)):
    return pr.Rulebook(head="Y_pcgr_core", consequent_kind="d_model", rules=tuple(rules),
                       class_labels={0: "negative", 1: "positive"}, policy=pr.DEFAULT_POLICY,
                       discovery=tuple({"matched": m} for m in matched), n_discovery_rows=125, exclusions=(),
                       certification=tuple({"tier": t, "matched": 0, "correct": 0} for t in tiers))


def test_accounting_follows_route_case_and_codes():
    book = rulebook()
    reasons = [None, None, None, None, {"a": "FEATURE_DOMAIN_BLOCKED"}, None]
    accounts = routes.account_frame(book, pd.DataFrame(CASES), unavailable_reasons=reasons)
    frame = pr.route_frame(book, pd.DataFrame(CASES))
    assert [a.route for a in accounts] == frame["route"].tolist() == [
        "certified", "provisional", "uncertified", "default", "default", "certified"]
    assert [a.consequent for a in accounts] == frame["consequent"].tolist()
    assert accounts[0].conflict_encounter and accounts[0].reason_codes == ("MATCH_CONFLICTING_CONSEQUENTS",)
    assert [a.reason_codes for a in accounts[1:4]] == [(), (), ("MATCH_SOFT_ONLY",)]
    assert accounts[4].reason_codes == ("FEATURE_DOMAIN_BLOCKED", "MATCH_MISSING_REQUIRED_SYMBOL", "MATCH_SOFT_ONLY")
    assert [a.near_miss_rule for a in accounts] == [None, None, None, "all_but_one (PENDING_A7)",
                                                    "all_but_one (PENDING_A7)", None]
    assert accounts[5].reason_codes == ()
    assert [a.no_certified_rule_evidence for a in accounts] == [False, False, False, True, True, False]


def test_counts_partition_valid_cases_and_keep_qc_apart():
    book = rulebook()
    accounts = routes.account_frame(book, pd.DataFrame(CASES + [{"a": 1.0, "b": "present"}]),
                                    qc_reasons=[None] * 6 + ["INPUT_QC_BLOCKED"])
    assert accounts[-1].route == "QC_ABSTAIN" and accounts[-1].consequent is None
    counts = routes.account_counts(accounts)
    assert counts["routes"] == {"certified": 2, "provisional": 1, "uncertified": 1, "default": 2}
    assert counts["n_valid_A"] == sum(counts["routes"].values()) == 6
    assert counts["qc_abstain"] == 1 and counts["n_attempted"] == 7
    assert counts["no_certified_rule_evidence"] == 2 and counts["conflict_encounters"] == 1
    assert set(counts["reason_codes"]) <= set(routes.REASON_CODES)


def test_unstable_flag_is_recorded_without_changing_the_route():
    book = rulebook()
    plain = routes.account_case(book, CASES[1])
    flagged = routes.account_case(book, CASES[1], unstable_features={"a", "not_in_rulebook"})
    assert (flagged.route, flagged.consequent) == (plain.route, plain.consequent)
    assert flagged.unstable_features == ("a",) and "FEATURE_UNSTABLE" in flagged.reason_codes


def test_near_miss_all_but_one_and_the_unreachable_literal_floor():
    book = rulebook()
    out = routes.account_case(book, CASES[3])                      # v4: every antecedent but one satisfied (A7)
    assert out.route == "default" and out.reason_codes == ("MATCH_SOFT_ONLY",)
    assert out.near_miss_rule == "all_but_one (PENDING_A7)" and out.to_dict()["near_miss_rule"] == out.near_miss_rule
    (miss,) = out.near_misses
    assert miss["rule_index"] == 2 and miss["similarity"] == 0.5 and miss["n_mismatch"] == 1
    assert miss["mismatches"][0]["feature"] == "b"
    # E16 as written (similarity >= 0.75) is unreachable with at most 3 conditions per rule (D39)
    literal = routes.account_case(book, CASES[3], soft=routes.DEFAULT_SOFT)
    assert literal.reason_codes == ("MATCH_NONE",) and literal.near_misses == ()
    assert literal.near_miss_rule == "e16_literal"
    floor = routes.DEFAULT_SOFT.min_similarity
    assert all(hold / length < floor for length in (1, 2, 3) for hold in range(length))
    # a near miss never changes the route or the decision
    assert (out.route, out.rule_index, out.consequent) == (literal.route, literal.rule_index, literal.consequent)
    # all but one: L_r >= 2 and exactly one mismatching or unavailable antecedent, similarity (L_r - 1)/L_r
    v4 = routes.V4_SOFT
    assert [v4.admits(n, h) for n, h in ((1, 0), (2, 1), (2, 0), (3, 2), (3, 1), (3, 3))] == [
        False, True, False, True, False, False]


def test_v4_near_miss_block_and_refusals():
    block = {"min_antecedents": 2, "satisfied": "all_but_one", "max_listed": 5,
             "ranking": ["similarity", "discovery_support", "rule_id"], "changes_decision_or_route": False}
    assert routes.SoftMatchPolicy.from_config({"near_miss": block}) == routes.V4_SOFT
    for bad in ({"changes_decision_or_route": True}, {"satisfied": "similarity_0.75"}, {"ranking": ["rule_id"]}):
        with pytest.raises(ValueError):
            routes.SoftMatchPolicy.from_config({"near_miss": {**block, **bad}})
    with pytest.raises(ValueError):
        routes.SoftMatchPolicy(rule="all_but_one", max_mismatch_or_unavailable=2)
    with pytest.raises(ValueError):
        routes.SoftMatchPolicy(rule="nearest")


def test_invalid_codes_are_refused():
    book = rulebook()
    with pytest.raises(ValueError):
        routes.account_case(book, CASES[0], qc_reason="MATCH_NONE")
    with pytest.raises(ValueError):
        routes.account_case(book, CASES[4], unavailable_reasons={"a": "FEATURE_UNSTABLE"})


def test_registry_and_soft_policy_agree_with_the_module(reason_codes):
    assert {c["code"] for c in reason_codes["codes"]} == set(routes.REASON_CODES)
    assert set(reason_codes["routes"]) == set(routes.V3_ROUTES)
    yaml = pytest.importorskip("yaml")
    cfg = yaml.safe_load((REPO / "configs" / "rule_policy.yaml").read_text(encoding="utf-8"))
    assert routes.SoftMatchPolicy.from_config(cfg) == routes.DEFAULT_SOFT


# ----------------------------------------------------------------------------- frozen bundle (§12.3)


def bundle(book):
    rng = np.random.default_rng(SEED_SYNTHETIC)
    return {"A": rng.normal(size=(40, 3)), "T": np.array([[1.0, 0.2], [0.0, 0.3], [-0.5, 0.1]]),
            "c": np.array([0.0, 0.5]), "features": ["a", "b"], "boolean_thresholds": {"b": (0.4, 0.6)},
            "rulebook": book, "qc_ok": np.r_[np.ones(39, dtype=bool), [False]],
            "references": {"B": rng.normal(size=(40, 2)), "Y": rng.integers(0, 2, 40), "ids": ["p"] * 40}}


def test_run_bundle_routes_identical_with_true_and_sentinel_references():
    b = bundle(rulebook())
    true, sentinel = routes.run_bundle(b, references="true"), routes.run_bundle(b, references="sentinel")
    assert true == sentinel and len(true) == 40
    assert true[-1]["route"] == "QC_ABSTAIN"
    assert len({r["route"] for r in true[:-1]}) >= 3                  # the fixture exercises several routes
    with pytest.raises(ValueError):
        routes.run_bundle(b, references="none")


def test_inference_view_refuses_sealed_keys():
    from cxr_audit.data.splits import LeakageError

    view = routes.InferenceView(bundle(rulebook()))
    with pytest.raises(LeakageError):
        _ = view["references"]
    with pytest.raises(LeakageError):
        view.get("references")
    assert "references" not in set(view) and len(view) == 7


def test_run_bundle_accepts_canonical_json_and_masked_ridge():
    from cxr_audit.transition.ridge import MaskedRidge

    book = rulebook()
    b = bundle(book)
    expected = routes.run_bundle(b)
    as_json = {**b, "rulebook": json.loads(pr.render_json(book))}
    assert routes.run_bundle(as_json) == expected
    ridge = MaskedRidge(W=b["T"], c=b["c"], lam=np.zeros(2))
    assert routes.run_bundle({**{k: v for k, v in b.items() if k != "c"}, "T": ridge}) == expected
