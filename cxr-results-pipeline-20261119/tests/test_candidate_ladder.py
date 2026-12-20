"""Rough-set granules and the candidate ladder L1-L3 feeding the list learner (SPECIFICATION.md 4.0.0 §11.2, §11.5,
§11.6; ADR-0004 decisions 18-21). Hand-computed synthetic tables only; never cohort results.
"""
from __future__ import annotations

import pytest
from conftest import REPO, SEED_SYNTHETIC, require_module

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
rough = require_module("cxr_audit.semtra.roughsets")
pr = require_module("cxr_audit.semtra.production_rules")
wedd = require_module("cxr_audit.semtra.wedd")


def blocks(spec):
    """Rows from (a, b, n_rows, n_positive) blocks."""

    rows, y = [], []
    for a, b, n, n_pos in spec:
        for i in range(n):
            rows.append({"a": a, "b": b})
            y.append(1 if i < n_pos else 0)
    return pd.DataFrame(rows), np.array(y)


# P: a high & b yes (38/40 positive); N1: a low & yes; N2: a high & no (3/60 positive); N3: a low & no
TABLE = [(0.8, "yes", 40, 38), (0.2, "yes", 60, 0), (0.8, "no", 60, 3), (0.2, "no", 40, 0)]
ATTRS = {"a": wedd.bin_predicates("a", [0.5]), "b": wedd.level_predicates("b", ("no", "yes"))}


def test_ladder_level_boundaries():
    level = rough.ladder_level
    assert level(30, 27) == "L1" and level(30, 26) == "L2" and level(30, 24) == "L2" and level(30, 23) == "L3"
    assert level(29, 29) == "L3" and level(20, 14) == "L3" and level(19, 19) is None and level(29, 20) is None
    assert level(0, 0) is None


def test_policy_ladder_is_read_from_rules_yaml():
    yaml = pytest.importorskip("yaml")
    cfg = yaml.safe_load((REPO / "configs" / "v4" / "rules.yaml").read_text(encoding="utf-8"))
    policy = pr.RulePolicy.from_config(cfg)
    assert policy.ladder == (("L1", 0.90, 30), ("L2", 0.80, 30), ("L3", 0.70, 20)) and policy.beta == 0.10
    assert policy.max_conditions == 3 and cfg["candidate_ladder"]["search_per_consequent_class"] == ["positive",
                                                                                                    "negative"]


def test_hand_computed_pool_reduction_and_levels():
    data, y = blocks(TABLE)
    pool = rough.candidate_ladder(data, y, ATTRS)
    got = {c.canonical_key: (c.level, c.support, c.correct, c.strict_on_discovery) for c in pool.candidates}
    assert got == {
        "a|>|0.5 AND b|==|yes => 1": ("L1", 40, 38, False),     # the planted positive granule, irreducible
        "a|<=|0.5 => 0": ("L1", 100, 100, True),                # {a low, b yes/no} reduced to a low
        "b|==|no => 0": ("L1", 100, 97, False),                 # {a high, b no} reduced to b no
    }
    assert pool.class_ineligible == () and pool.reason_codes == ()
    diag = pool.diagnostics
    assert diag["n_reduced_unique"] == 3 and diag["n_after_superset_removal"] == 3 and diag["n_subsets"] == 3
    assert diag["class_support"] == {"1": 41, "0": 159} and diag["excluded_by_subset"]["a+b"] == 0
    neg = pool.by_class(0)
    assert [c.canonical_key for c in neg] == ["a|<=|0.5 => 0", "b|==|no => 0"]   # L1, then the larger Wilson LB
    assert all(r.level == "L1" for r in pool.rules)


def test_pool_feeds_learn_rulebook_directly():
    data, y = blocks(TABLE)
    pool = rough.candidate_ladder(data, y, ATTRS)
    book = pr.learn_rulebook(pool, data, y, head="Y_pcgr_core")
    assert [(r.names, r.consequent) for r in book.rules] == [
        (("a <= 0.5",), 0), (("b == no",), 0), (("a > 0.5", "b == yes"), 1), ((), 0)]
    assert [r.level for r in book.rules[:-1]] == ["L1", "L1", "L1"]
    certified = pr.certify(book, data, y)
    routes = pr.route_frame(certified, data)
    assert set(routes["route"]) <= set(pr.ROUTES)


def test_consequent_support_gate_marks_class_ineligible():
    data, y = blocks([(0.8, "yes", 19, 19), (0.2, "yes", 60, 0), (0.8, "no", 60, 0), (0.2, "no", 40, 0)])
    pool = rough.candidate_ladder(data, y, ATTRS)
    assert pool.class_ineligible == (1,) and pool.reason_codes == ("CLASS_INELIGIBLE",)
    assert pool.by_class(1) == () and pool.by_class(0)
    book = pr.learn_rulebook(pool, data, y, head="Y_pcgr_core")
    # the ineligible class can appear only as the default consequent (SPECIFICATION.md §11.2)
    assert all(r.consequent == 0 for r in book.rules[:-1]) and book.rules[-1].is_default
    assert book.rules[-1].consequent == 1                        # the 19 positives stay uncovered


def test_unavailable_states_never_act_as_literals():
    data, y = blocks(TABLE)
    data.loc[:9, "b"] = None                                    # 10 positive-block anchors lose b
    data.loc[10:14, "a"] = np.nan
    pool = rough.candidate_ladder(data, y, ATTRS)
    diag = pool.diagnostics
    assert diag["excluded_by_subset"] == {"a": 5, "b": 10, "a+b": 15}
    pos = {c.canonical_key: c for c in pool.by_class(1)}["a|>|0.5 AND b|==|yes => 1"]
    assert (pos.support, pos.correct) == (25, 23)               # rows 15..39 of the positive block
    assert pos.level == "L3"                                    # 23/25 = 0.92 but support 25 < 30


def test_pool_limit_and_order_per_class():
    data, y = blocks(TABLE)
    pool = rough.candidate_ladder(data, y, ATTRS, max_per_class=1)
    assert [c.canonical_key for c in pool.candidates] == ["a|>|0.5 AND b|==|yes => 1", "a|<=|0.5 => 0"]
    assert pool.diagnostics["n_excluded_by_limit"] == {"1": 0, "0": 1}


def random_table(seed, n=400, q=5):
    rng = np.random.default_rng(seed)
    data = pd.DataFrame({f"s{j}": rng.choice(["lo", "mid", "hi"], n) for j in range(q)})
    logit = (data["s0"] == "hi") * 2.5 + (data["s1"] == "lo") * 2.0 - 2.0
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(int)
    attrs = {c: wedd.level_predicates(c, ("lo", "mid", "hi")) for c in data.columns}
    return data, y, attrs


def test_structural_guarantees_on_a_random_table():
    data, y, attrs = random_table(SEED_SYNTHETIC)
    pool = rough.candidate_ladder(data, y, attrs)
    assert len(pool) > 0
    keys = [c.canonical_key for c in pool.candidates]
    assert len(keys) == len(set(keys))
    rank = {"L1": 0, "L2": 1, "L3": 2}
    for c in pool.candidates:
        assert 1 <= c.rule.n_conditions <= 3 and c.level == rough.ladder_level(c.support, c.correct)
        mask = c.rule.mask(data)
        assert (mask.sum(), (y[mask] == c.consequent).sum()) == (c.support, c.correct)
        assert c.strict_on_discovery == (c.support == c.correct)
        for o in pool.candidates:            # no strictly redundant superset: same consequent, level at least as good
            if o.consequent == c.consequent and set(o.rule.names) < set(c.rule.names):
                assert rank[o.level] > rank[c.level]
    again = rough.candidate_ladder(data, y, attrs)
    assert again.to_dict() == pool.to_dict()                     # deterministic


def test_invalid_attribute_definitions_are_refused():
    data, y = blocks(TABLE)
    with pytest.raises(ValueError, match="snap"):
        rough.candidate_ladder(data, y, {"a": wedd.bin_predicates("a", [0.5123])})
    overlap = (pr.Predicate("a", "<=", 0.5), pr.Predicate("a", "<=", 0.9))
    with pytest.raises(ValueError, match="overlap"):
        rough.candidate_ladder(data, y, {"a": overlap})
    with pytest.raises(ValueError):
        rough.candidate_ladder(data, y + 1, ATTRS)
    with pytest.raises(pr.TautologyError):
        rough.candidate_ladder(data.rename(columns={"b": "consolidation"}), y,
                               {"consolidation": wedd.level_predicates("consolidation", ("no", "yes"))},
                               head="Y_pcgr_core")


def test_granules_strict_flag_and_approximation_exclusions():
    signatures = {"p": "s0", "q": "s0", "r": "s1", "s": None}
    decisions = {"p": 1, "q": 1, "r": 0, "s": 1}
    gs = rough.granules(signatures, decisions, beta=0.10)
    assert [(g.signature, g.tier, g.strict_on_discovery) for g in gs] == [
        ("s0", "VARIABLE_PRECISION", True), ("s1", "VARIABLE_PRECISION", True)]
    approx = rough.approximations(signatures, decisions, decision_value=1)
    assert approx.lower == {"p", "q"} and approx.n_excluded == 1 and approx.n_complete == 3
    assert rough._majority({0: 1, 1: 1}, 0) == 0                  # majority ties go to the negative class
    assert rough.positive_region({"a": "s0", "b": "s0", "c": "s1"}, {"a": 1, "b": 0, "c": 0}) == pytest.approx(1 / 3)


def test_a_better_level_superset_is_not_redundant():
    # {a low} => 0 is L3 (70/95); {a low, b no} => 0 is a pure L1 conjunction and must stay in the pool, because
    # dropping its condition worsens the level (the backward-deletion criterion of §11.5).
    data, y = blocks([(0.2, "no", 70, 0), (0.2, "yes", 25, 25), (0.8, "no", 40, 40), (0.8, "yes", 40, 40)])
    pool = rough.candidate_ladder(data, y, ATTRS)
    got = {c.canonical_key: c.level for c in pool.candidates if c.consequent == 0}
    assert got == {"a|<=|0.5 => 0": "L3", "a|<=|0.5 AND b|==|no => 0": "L1"}
