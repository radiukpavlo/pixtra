"""CERTIFIED-minority label emitted by certification (SPECIFICATION.md 4.0.0 §11.8, E34; A7 amendment 3, pending the
PI's approval). Hand-built synthetic rulebooks and decisions only; never cohort results.
"""
from __future__ import annotations

import pytest
from conftest import REPO, require_module

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pr = require_module("cxr_audit.semtra.production_rules")
es = require_module("cxr_audit.eval.estimands")
P, R = pr.Predicate, pr.Rule


def certified(rules, a, y):
    book = pr.Rulebook(head="Y_pcgr_core", consequent_kind="d_model", rules=tuple(rules),
                       class_labels={0: "negative", 1: "positive"}, policy=pr.DEFAULT_POLICY,
                       discovery=tuple({"matched": 0} for _ in rules), n_discovery_rows=len(a), exclusions=())
    return pr.certify(book, pd.DataFrame({"a": a}), np.asarray(y)).certification


POS, NEG = R((P("a", ">", 0.0),), 1, "L3"), R((P("a", "<=", 0.0),), 0, "L1")


@pytest.mark.parametrize(("n_pos", "n_correct", "expected"), [
    (15, 14, True),     # m = 15, Wilson lower bound 0.70: PROVISIONAL, and CERTIFIED-minority
    (14, 13, False),    # m = 14 < 15
    (16, 11, False),    # precision 0.69: Wilson lower bound below 0.60
    (40, 40, False),    # CERTIFIED: the label is for rules that are not CERTIFIED
])
def test_positive_rule_label(n_pos, n_correct, expected):
    a = np.r_[np.ones(n_pos), -np.ones(20)]
    y = np.r_[np.ones(n_correct), np.zeros(n_pos - n_correct), np.zeros(20)].astype(int)
    pos, neg, default = certified((POS, NEG, R((), 0, None, is_default=True)), a, y)
    assert pos["certified_minority"] is expected and pos["certified_minority_status"] == "PENDING_A7"
    assert (pos["tier"] == "CERTIFIED") is (n_pos == 40)
    assert neg["certified_minority"] is False and neg["matched"] == 20       # negative rules never carry it
    assert default["certified_minority"] is False and default["matched"] == 0
    assert es.certified_minority(pos, 1) is expected                           # estimands reads the emitted field


def test_positive_default_can_carry_the_label_and_tiers_are_unchanged():
    a = np.r_[np.ones(15), -np.ones(20)]
    y = np.r_[np.ones(14), np.zeros(1), np.zeros(20)].astype(int)
    _, default = certified((NEG, R((), 1, None, is_default=True)), a, y)
    assert default["certified_minority"] is True and default["matched"] == 15
    plain = {k: v for k, v in default.items() if not k.startswith("certified_minority")}
    assert plain["tier"] == pr.assign_tier(plain["matched"], plain["correct"], pr.DEFAULT_POLICY)


def test_thresholds_come_from_the_frozen_rules_config():
    yaml = pytest.importorskip("yaml")
    cfg = yaml.safe_load((REPO / "configs" / "v4" / "rules.yaml").read_text(encoding="utf-8"))
    policy = pr.RulePolicy.from_config(cfg)
    block = cfg["certification"]["certified_minority"]
    assert (policy.minority_min_matched, policy.minority_min_wilson_lb) == (block["min_matched"],
                                                                           block["min_wilson_lower_bound"])
    bad = {**cfg, "certification": {**cfg["certification"], "certified_minority": {**block, "consequent_class": "negative"}}}
    with pytest.raises(ValueError):
        pr.RulePolicy.from_config(bad)
