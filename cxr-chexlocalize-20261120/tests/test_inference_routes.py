"""Routing, no tautology and no reference at inference (Section 15.2 items 8-10; Section 11.7)."""
from __future__ import annotations

import pytest
from conftest import require_module


@pytest.fixture
def infer():
    return require_module("cxr_audit.semtra.routes")


def _rule(rule_id, antecedents, consequent):
    return {"rule_id": rule_id, "antecedents": antecedents, "consequent": consequent, "eligibility": "ELIGIBLE", "training_antecedent_n_patients": 40}


def test_single_consequent_exact_accept(infer):
    rules = [_rule("r1", {"box_union_fraction": 2, "box_band_count": 1}, 1)]
    out = infer.route({"box_union_fraction": 2, "box_band_count": 1}, rules)
    assert out.route == "EXACT_ACCEPT" and out.consequent == 1


def test_conflict_never_emits_a_label(infer):
    rules = [_rule("r1", {"box_union_fraction": 2}, 1), _rule("r2", {"box_band_count": 1}, 0)]
    out = infer.route({"box_union_fraction": 2, "box_band_count": 1}, rules)
    assert out.route == "CONFLICT_ABSTAIN" and out.consequent is None
    assert "MATCH_CONFLICTING_CONSEQUENTS" in out.reason_codes


def test_soft_only_returns_candidates_not_label(infer):
    # one mismatch among four antecedents: similarity 3/4 = 0.75 meets the soft floor (configs/rule_policy.yaml, soft_match)
    antecedents = {"box_union_fraction": 2, "box_band_count": 1, "box_n": 0, "box_span_width": 1}
    out = infer.route({**antecedents, "box_n": 3}, [_rule("r1", antecedents, 1)])
    assert out.route == "SOFT_ABSTAIN" and out.consequent is None and len(out.candidates) == 1


def test_unavailable_feature_and_no_match(infer):
    rules = [_rule("r1", {"box_union_fraction": 2, "box_band_count": 1}, 1)]
    out = infer.route({"box_union_fraction": None, "box_band_count": 0}, rules)
    assert out.route == "NO_MATCH_ABSTAIN"


def test_empty_rulebook_route(infer):
    out = infer.route({"box_union_fraction": 2}, [])
    assert out.route == "EMPTY_RULEBOOK_ABSTAIN" and "RULEBOOK_EMPTY" in out.reason_codes


def test_routes_partition(infer):
    cases = [{"box_union_fraction": 2, "box_band_count": 1}, {"box_union_fraction": None, "box_band_count": 0}]
    rules = [_rule("r1", {"box_union_fraction": 2, "box_band_count": 1}, 1)]
    counts = infer.route_counts(cases, rules)
    assert sum(counts.values()) == len(cases)


def test_no_tautology_audit():
    rules_mod = require_module("cxr_audit.semtra.rules")
    with pytest.raises(rules_mod.TautologyError):
        rules_mod.check_no_tautology(antecedent_columns=["opacity_core", "box_n"], consequent="Y_pcgr_core")


def test_reference_substitution_leaves_routes_unchanged(tmp_path):
    infer = require_module("cxr_audit.semtra.routes")
    harness = require_module("cxr_audit.provenance")
    bundle = harness.synthetic_frozen_bundle(tmp_path)
    routes_true = infer.run_bundle(bundle, references="true")
    routes_sentinel = infer.run_bundle(bundle, references="sentinel")
    assert routes_true == routes_sentinel
