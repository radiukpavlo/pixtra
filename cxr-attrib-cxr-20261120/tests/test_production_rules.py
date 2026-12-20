"""Production rulebooks (ADR-0004 decisions 18-21): list learner, tie-breaks, cap, default rule, class-coverage
guarantee, tiers, snapping, routing, tautology exclusions and byte-identical rendering, and the pure §11.8
semantic-support helpers. Synthetic toy data only.
"""
from __future__ import annotations

import dataclasses
import json
import math

import pytest
from conftest import SEED_SYNTHETIC, require_module

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pr = require_module("cxr_audit.semtra.production_rules")

P, R, Policy = pr.Predicate, pr.Rule, pr.RulePolicy
FEATURES = [f"f{i:02d}" for i in range(20)] + ["a1", "b1", "always"]


def state_rule(feature, consequent, level="L1", extra=()):
    return R((P(feature, "==", "yes"), *extra), consequent, level)


def toy(blocks, filler=(0, 0)):
    """Rows where exactly one feature is 'yes' per block: (feature, n_rows, n_positive); then filler rows."""

    rows, y = [], []
    for feature, n, n_pos in blocks:
        for i in range(n):
            row = {f: "no" for f in FEATURES}
            row["always"] = "yes"
            row[feature] = "yes"
            if feature == "a1":
                row["b1"] = "yes"
            rows.append(row)
            y.append(1 if i < n_pos else 0)
    n_fill, n_fill_pos = filler
    for i in range(n_fill):
        rows.append({**{f: "no" for f in FEATURES}, "always": "yes"})
        y.append(1 if i < n_fill_pos else 0)
    return pd.DataFrame(rows), np.array(y)


def learn(cands, data, y, **kw):
    kw.setdefault("exclusions", ())
    return pr.learn_rulebook(cands, data, y, head="toy", **kw)


# ----------------------------------------------------------------------------- learner


def test_never_empty_default_majority_and_negative_tie():
    data, y = toy([], filler=(10, 5))
    book = learn([], data, y)
    assert len(book.rules) == 1 and book.rules[0].is_default and book.rules[0].consequent == 0
    data, y = toy([], filler=(10, 6))
    assert learn([], data, y).rules[0].consequent == 1


def test_ladder_level_beats_precision():
    data, y = toy([("f00", 40, 40), ("f01", 40, 36)], filler=(40, 0))
    book = learn([state_rule("f00", 1, "L2"), state_rule("f01", 1, "L1")], data, y)
    assert [r.names for r in book.rules[:2]] == [("f01 == yes",), ("f00 == yes",)]


def test_wilson_lower_bound_breaks_level_ties():
    data, y = toy([("f00", 40, 36), ("f01", 40, 40)], filler=(40, 0))
    book = learn([state_rule("f00", 1), state_rule("f01", 1)], data, y)
    assert book.rules[0].names == ("f01 == yes",)


def test_selection_key_order_support_conditions_lexical():
    pol = Policy()
    one, two = state_rule("b1", 1), state_rule("a1", 1, extra=(P("always", "==", "yes"),))
    base = {"matched": 40, "wilson_lb": 0.8}
    assert pr.selection_key(one, {**base, "matched": 50}, pol) < pr.selection_key(one, base, pol)      # support
    assert pr.selection_key(one, base, pol) < pr.selection_key(two, base, pol)                          # fewer conditions
    assert pr.selection_key(state_rule("a1", 1), base, pol) < pr.selection_key(state_rule("b1", 1), base, pol)  # lexical
    assert pr.selection_key(one, {"matched": 29, "wilson_lb": 0.99}, pol) > pr.selection_key(one, base, pol)  # not qualifying


def test_fewer_conditions_and_lexical_order_on_data():
    data, y = toy([("a1", 40, 40)], filler=(40, 0))         # a1 and b1 mark the same rows
    cands = [state_rule("b1", 1), state_rule("a1", 1, extra=(P("always", "==", "yes"),)), state_rule("a1", 1)]
    book = learn(cands, data, y)
    assert book.rules[0].names == ("a1 == yes",)
    assert len(book.rules) == 2                              # the twins no longer qualify on uncovered rows


def test_cap_is_respected():
    blocks = [(f"f{i:02d}", 30, 30) for i in range(20)]
    data, y = toy(blocks, filler=(100, 0))
    cands = [state_rule(f, 1) for f, _, _ in blocks]
    assert len(learn(cands, data, y).rules) == 13            # 12 rules + default
    assert len(learn(cands, data, y, policy=Policy(max_rules=3)).rules) == 4


def test_unsupported_candidates_never_enter():
    data, y = toy([("f00", 19, 19), ("f01", 30, 30)], filler=(60, 0))
    book = learn([state_rule("f00", 1, "L3"), state_rule("f01", 1, "L1")], data, y)
    assert [r.names for r in book.rules[:-1]] == [("f01 == yes",)]


def test_class_coverage_guarantee_replaces_the_last_rule():
    data, y = toy([("f00", 40, 0), ("f01", 40, 0), ("f02", 20, 15)], filler=(40, 0))
    cands = [state_rule("f00", 0), state_rule("f01", 0), state_rule("f02", 1, "L3")]
    book = learn(cands, data, y, policy=Policy(max_rules=2))
    assert [r.names for r in book.rules[:-1]] == [("f00 == yes",), ("f02 == yes",)]
    assert book.class_coverage_replacement == {"replaced": ["f01 == yes"], "replaced_consequent": 0,
                                               "by": ["f02 == yes"]}
    plain = learn(cands[:2], data, y, policy=Policy(max_rules=2))
    assert plain.class_coverage_replacement is None
    off = learn(cands, data, y, policy=Policy(max_rules=2, class_coverage_guarantee=False))
    assert all(r.consequent == 0 for r in off.rules)


def test_class_coverage_guarantee_appends_below_the_cap():
    # f02 (positive, L3) is supported only on rows already covered by f00, so the search stops after the two
    # negative rules with room left under the cap; the guarantee then appends the positive rule.
    data, y = toy([("f00", 40, 0), ("f01", 40, 0), ("f02", 20, 15)], filler=(40, 0))
    cands = [state_rule("f00", 0), state_rule("f01", 0), state_rule("f02", 1, "L3")]
    book = learn(cands, data, y, policy=Policy(max_rules=12))
    assert any(r.consequent == 1 for r in book.rules[:-1])
    if book.class_coverage_replacement is not None:
        assert book.class_coverage_replacement["replaced"] is None


def test_legibility_limits():
    data, y = toy([("f00", 40, 40)])
    four = state_rule("f00", 1, extra=tuple(P(f, "==", "no") for f in ("f01", "f02", "f03")))
    with pytest.raises(pr.LegibilityError):
        learn([four], data, y)
    with pytest.raises(pr.LegibilityError):
        P("size", "!=", 1.0)
    with pytest.raises(pr.LegibilityError):
        P("effusion", "==", 1)
    with pytest.raises(pr.LegibilityError):
        state_rule("f00", 1, extra=(P("f00", "==", "yes"),))


def test_tautology_excluded_predicates_are_rejected():
    data, y = toy([("f00", 40, 40)])
    data["opacity_core"] = "yes"
    bad = R((P("opacity_core", "==", "yes"),), 1, "L1")
    with pytest.raises(pr.TautologyError):
        pr.learn_rulebook([bad], data, y, head="Y_pcgr_core")
    with pytest.raises(pr.TautologyError):
        pr.check_no_tautology(["box_n", "consolidation"], "Y_pcgr_core")
    pr.check_no_tautology(["box_n"], "Y_pcgr_core")
    with pytest.raises(ValueError):
        pr.learn_rulebook([], data, y, head="unregistered_head")


# ----------------------------------------------------------------------------- snapping, tiers, routing


def test_snapping_two_significant_figures_and_named_levels():
    assert pr.snap_threshold(0.1234) == 0.12 and pr.snap_threshold(1234.0) == 1200.0
    assert pr.snap_threshold(-0.0456) == -0.046 and pr.snap_threshold(0.0) == 0.0
    p = P("size", ">", 0.1234).snapped()
    assert p.value == 0.12 and p.name == "size > 0.12"
    named = P("size", ">", 0.18).snapped(named_levels={"small": 0.1, "large": 0.3})
    assert (named.value, named.named_level) == (0.1, "small")


def test_snapping_happens_before_certification_and_routing():
    rng = np.random.default_rng(SEED_SYNTHETIC)
    size = np.concatenate([rng.uniform(0.2, 0.9, 40), rng.uniform(0.0, 0.1, 40)])
    data = pd.DataFrame({"size": size})
    y = np.array([1] * 40 + [0] * 40)
    book = learn([R((P("size", ">", 0.1234),), 1, "L1")], data, y)
    assert book.rules[0].predicates[0].value == 0.12
    val = pd.DataFrame({"size": [0.121] * 30 + [0.05] * 10})
    certified = pr.certify(book, val, np.array([1] * 30 + [0] * 10))
    assert certified.certification[0]["matched"] == 30       # 0.121 > 0.12 (snapped), although < 0.1234
    route = pr.route_case(certified, {"size": 0.121})
    assert (route.route, route.rule_index, route.consequent) == ("certified", 0, 1)


def test_wilson_and_tier_boundaries():
    lb28, lb27 = pr.wilson_interval(28, 30)[0], pr.wilson_interval(27, 30)[0]
    assert lb28 == pytest.approx(0.7868, abs=1e-4) and lb27 == pytest.approx(0.7438, abs=1e-4)
    assert pr.assign_tier(30, 28) == "CERTIFIED"
    assert pr.assign_tier(30, 27) == "PROVISIONAL"            # LB just below 0.75, point precision 0.90
    assert pr.assign_tier(29, 29) == "PROVISIONAL"            # fewer than 30 matched
    assert pr.assign_tier(10, 8) == "PROVISIONAL"
    assert pr.assign_tier(10, 7) == "UNCERTIFIED"
    assert pr.assign_tier(9, 9) == "UNCERTIFIED"
    assert pr.assign_tier(0, 0) == "UNCERTIFIED"


def test_certification_uses_first_fire_counts_and_routes():
    data, y = toy([("f00", 40, 40), ("f01", 40, 40)], filler=(40, 0))
    book = learn([state_rule("f00", 1), state_rule("f01", 1)], data, y)
    val, _ = toy([("f00", 30, 0), ("f01", 30, 0)], filler=(40, 0))
    y_val = np.array([1] * 28 + [0] * 2 + [1] * 27 + [0] * 3 + [0] * 40)
    order = [r.names[0][:3] if not r.is_default else "default" for r in book.rules]
    cert = pr.certify(book, val, y_val)
    tiers = dict(zip(order, (c["tier"] for c in cert.certification)))
    assert tiers == {"f00": "CERTIFIED", "f01": "PROVISIONAL", "default": "CERTIFIED"}
    routes = pr.route_frame(cert, val)
    assert routes["route"].value_counts().to_dict() == {"certified": 30, "provisional": 30, "default": 40}
    assert pr.route_case(cert, {"f00": None, "f01": None}).route == "default"   # unavailable never matches
    with pytest.raises(ValueError):
        pr.route_case(book, {"f00": "yes"})                   # uncertified rulebooks are not routed


# ----------------------------------------------------------------------------- rendering


def test_rendering_is_byte_identical_and_order_independent():
    rng = np.random.default_rng(SEED_SYNTHETIC + 1)
    data, y = toy([("f00", 40, 38), ("f01", 30, 0), ("f02", 25, 20)], filler=(50, 5))
    data["size"] = rng.uniform(0, 1, len(data))
    cands = [state_rule("f00", 1), state_rule("f01", 0, "L2"), state_rule("f02", 1, "L3"),
             R((P("size", ">", 0.987654, display_name="Extent", display_unit="fraction"),), 1, "L3")]
    labels = {0: "the model does not predict the finding", 1: "the model predicts the finding"}
    a = learn(cands, data, y, class_labels=labels, metadata={"cell_id": "cnxt_grid", "seed": 17})
    b = learn(list(reversed(cands)), data, y, class_labels=labels, metadata={"seed": 17, "cell_id": "cnxt_grid"})
    assert pr.render_json(a) == pr.render_json(b)
    assert pr.render_markdown(a) == pr.render_markdown(b)
    ca, cb = pr.certify(a, data, y), pr.certify(b, data, y)
    assert pr.render_json(ca).encode("utf-8") == pr.render_json(cb).encode("utf-8")
    md = pr.render_markdown(ca)
    assert "If f00 is yes, then the model predicts the finding." in md
    assert "Formal: `(f00 == yes) => d_model[toy] = 1`" in md
    assert "Default rule" in md and md.endswith("\n")
    doc = pr.render_json(ca)
    assert '"schema": "cxr_audit.production_rulebook/1"' in doc and "NaN" not in doc


def test_right_closed_bins_and_integer_counts():
    df = pd.DataFrame({"size": [0.1, 0.2, 0.3], "count": [2, 3, 4]})
    assert P("size", "<=", 0.2).mask(df).tolist() == [True, True, False]
    assert P("size", ">", 0.2).mask(df).tolist() == [False, False, True]
    assert P("size", "in", (0.1, 0.3)).mask(df).tolist() == [False, True, True]
    assert P("count", ">=", 3, integer=True).mask(df).tolist() == [False, True, True]
    with pytest.raises(pr.LegibilityError):
        P("size", ">=", 0.2)                      # ">=" only for integer counts
    with pytest.raises(pr.LegibilityError):
        P("count", "<=", 2.5, integer=True)       # integer counts need integer thresholds
    assert P.from_dict(P("size", "in", (0.1, 0.3)).to_dict()) == P("size", "in", (0.1, 0.3))
    assert P("size", "in", (0.1, 0.3)).name == "size in (0.1, 0.3]"


# ----------------------------------------------------------------------------- semantic support (SPEC §11.8)


wedd = require_module("cxr_audit.semtra.wedd")
hashing = require_module("cxr_audit.provenance.hashing")

BOOL = {"kind": "bool", "dtype": "bool", "unit": "none"}
FRACTION = {"kind": "fraction", "dtype": "float64", "unit": "fraction"}
COUNT = {"kind": "count", "dtype": "int32", "unit": "count"}
OTHER = {"kind": "other", "dtype": "float64", "unit": "mm"}
EFF, SIZE = P("eff", "==", "present"), P("size", ">", 0.05)
OBS0, OBS1, NA = ("OBSERVED", 0.0), ("OBSERVED", 1.0), ("NOT_APPLICABLE", float("nan"))
DISCOVERY = {"matched": 0, "correct": 0, "precision": None, "wilson_lb": 0.0, "wilson_ub": 1.0}


def bool_record(feature):
    """A reconstructed Boolean's frozen record whose logistic decoder puts a raw 0 above ``upper``."""

    return {"kind": "bool", "lower": 0.3, "upper": 0.7, "decoder": {"rule": "logistic", "a": 2.0, "b": 10.0},
            "predicates": [p.to_dict() for p in wedd.level_predicates(feature)]}


def bin_record(feature, kind, cuts):
    return {"kind": kind, "snapped_cuts": list(cuts),
            "predicates": [p.to_dict() for p in wedd.bin_predicates(feature, cuts, integer=kind == "count")]}


RECORDS = {"eff": bool_record("eff"), "size": bin_record("size", "fraction", (0.01, 0.05))}
SPECS = {"eff": BOOL, "size": FRACTION}


def book(*rules, kind="d_model"):
    rules = (*rules, R((), 0, None, is_default=True))
    return pr.Rulebook(head="toy", consequent_kind=kind, rules=rules, class_labels={0: "negative", 1: "positive"},
                       policy=Policy(), discovery=tuple(DISCOVERY for _ in rules), n_discovery_rows=0, exclusions=())


def cases(rows):
    """rows: (eff level, size, eff reference (state, value), size reference (state, value)) -> data, ids, reference."""

    ids = [f"s{i:03d}" for i in range(len(rows))]
    data = pd.DataFrame({"eff": [r[0] for r in rows], "size": [r[1] for r in rows]})
    values = np.array([[r[2][1], r[3][1]] for r in rows], dtype=float)
    states = np.array([[r[2][0], r[3][0]] for r in rows], dtype=object)
    return data, ids, pr.MeasuredReference(tuple(ids), ("eff", "size"), values, states)


def support(rulebook, data, ids, ref, records=RECORDS, specs=SPECS, **kw):
    return pr.semantic_support(rulebook, data, ids, ref, records, specs, **kw)


def entry(out, rule, feature, name=None):
    f = out["rules"][rule]["semantic_support_by_feature"][feature]
    return f if name is None else f["antecedents"][name]


def test_semantic_support_counts_a_first_fire_overlap_only_for_the_earlier_rule():
    rows = [("present", 0.5, OBS1, ("OBSERVED", 0.5))] * 3 + [("absent", 0.5, OBS0, ("OBSERVED", 0.5))] * 2
    data, ids, ref = cases(rows + [("absent", 0.0, OBS0, ("OBSERVED", 0.0))])
    out = support(book(R((EFF,), 1, "L1"), R((SIZE,), 1, "L1")), data, ids, ref)
    assert [r["n_decided"] for r in out["rules"]] == [3, 2, 1]
    assert entry(out, 1, "size", "size > 0.05")["n_comparable"] == 2       # the three overlap rows went to rule 0
    assert out["rules"][0]["decided_ids_sha256"] == hashing.hash_ids(ids[:3])
    assert out["anchor_ids_sha256"] == hashing.hash_ids(ids) and out["n_rows"] == 6
    assert out["schema"] == "cxr_audit.semantic_support/1"


def test_missing_observed_and_comparable_references_are_counted_apart():
    refs = [NA, NA, ("QC_BLOCKED", float("nan"))] + [OBS1] * 5 + [OBS0] * 2
    data, ids, ref = cases([("present", 0.0, r, ("OBSERVED", 0.0)) for r in refs]
                           + [("absent", 0.0, OBS1, ("OBSERVED", 0.0))] * 2)
    out = support(book(R((EFF,), 1, "L1")), data, ids, ref)
    f, a = entry(out, 0, "eff"), entry(out, 0, "eff", "eff == present")
    assert (f["reference_kind"], f["record_kind"], f["dtype"], f["unit"]) == ("native_boolean", "bool", "bool", "none")
    assert (f["n_decided"], f["n_reference_not_observed"], f["n_observed_reference"]) == (10, 3, 7)
    assert f["reference_states_not_observed"] == {"NOT_APPLICABLE": 2, "QC_BLOCKED": 1}
    assert f["reference_availability"] == 7 / 10                    # observed over decided, not comparable
    assert f["reference_availability_status"] == "OK"
    assert a["predicate"] == EFF.to_dict() and a["frozen_symbol"] == {"level": "present"}
    assert (a["n_observed_unusable"], a["observed_unusable_reasons"], a["n_comparable"], a["k_agree"]) == (0, {}, 7, 5)
    assert a["agreement"] == 5 / 7 and (a["wilson_lb"], a["wilson_ub"]) == pr.wilson_interval(5, 7)
    assert (a["flag_agreement_below_0_70"], a["flag_wilson_lb_below_0_50"], a["status"]) == (False, True, "OK")


def test_an_uncertain_antecedent_is_comparable_with_native_references_and_disagrees():
    data, ids, ref = cases([("uncertain", 0.0, r, ("OBSERVED", 0.0)) for r in (OBS1, OBS0, OBS1, NA)])
    a = entry(support(book(R((P("eff", "==", "uncertain"),), 1, "L1")), data, ids, ref), 0, "eff", "eff == uncertain")
    assert a["frozen_symbol"] == {"level": "uncertain"}
    assert (a["n_observed_unusable"], a["n_comparable"], a["k_agree"], a["agreement"]) == (0, 3, 0, 0.0)
    assert (a["wilson_lb"], a["wilson_ub"]) == pr.wilson_interval(0, 3)
    assert (a["flag_agreement_below_0_70"], a["flag_wilson_lb_below_0_50"], a["status"]) == (True, True, "OK")


def test_zero_decided_rows_and_all_missing_references_are_typed_not_zero():
    data, ids, ref = cases([("absent", 0.0, OBS0, ("OBSERVED", 0.0))] * 3)
    out = support(book(R((SIZE,), 1, "L1")), data, ids, ref)
    f, a = entry(out, 0, "size"), entry(out, 0, "size", "size > 0.05")
    assert f["n_decided"] == 0 and f["reference_availability"] is None
    assert (f["reference_availability_status"], f["reference_availability_reason"]) == ("NE", "EMPTY_DENOMINATOR")
    assert (a["n_comparable"], a["agreement"], a["wilson_lb"], a["wilson_ub"]) == (0, None, None, None)
    assert (a["flag_agreement_below_0_70"], a["flag_wilson_lb_below_0_50"]) == (None, None)
    assert (a["status"], a["reason"]) == ("NE", "EMPTY_DENOMINATOR")
    data, ids, ref = cases([("present", 0.0, NA, ("OBSERVED", 0.0))] * 7)
    out = support(book(R((EFF,), 1, "L1")), data, ids, ref)
    f, a = entry(out, 0, "eff"), entry(out, 0, "eff", "eff == present")
    assert (f["n_decided"], f["reference_states_not_observed"], f["reference_availability"]) == (
        7, {"NOT_APPLICABLE": 7}, 0.0)
    assert (a["n_comparable"], a["agreement"], a["status"], a["reason"]) == (0, None, "NE", "NO_COMPARABLE_REFERENCE")


def test_flags_are_strict_and_computed_before_rounding():
    assert pr.support_flags(0.70, 0.50) == (False, False)          # an exact boundary is not flagged
    assert pr.support_flags(6 / 10, None) == (True, None) and pr.support_flags(None, None) == (None, None)
    assert pr.support_flags(0.6999999, 0.4999999) == (True, True)
    assert (pr._plain(0.6999999), pr._plain(0.4999999)) == (0.7, 0.5)   # the rendered value hides the strict side
    lb14, lb15 = pr.wilson_interval(14, 20)[0], pr.wilson_interval(15, 20)[0]
    assert 0.47 < lb14 < 0.50 < lb15 < 0.55
    data, ids, ref = cases([("present", 0.0, r, ("OBSERVED", 0.0)) for r in [OBS1] * 14 + [OBS0] * 6])
    a = entry(support(book(R((EFF,), 1, "L1")), data, ids, ref), 0, "eff", "eff == present")
    assert (a["k_agree"], a["n_comparable"], a["agreement"], a["wilson_lb"]) == (14, 20, 0.7, lb14)
    assert (a["flag_agreement_below_0_70"], a["flag_wilson_lb_below_0_50"]) == (False, True)


def test_a_measured_boolean_is_its_native_level_never_recalibrated():
    rec = RECORDS["eff"]
    assert 1.0 / (1.0 + math.exp(-(2.0 * 0.0 + 10.0))) > rec["upper"]   # the reconstruction decoder would say present
    symbols, observed = pr.reference_symbols([0.0, 1.0, float("nan")], ["OBSERVED", "OBSERVED", "NOT_MENTIONED"],
                                             rec, BOOL)
    assert symbols.tolist() == ["absent", "present", None] and observed.tolist() == [True, True, False]


def test_numeric_references_take_their_right_closed_frozen_bin_in_registry_units():
    frac = RECORDS["size"]
    assert pr.reference_kind(frac, FRACTION) == "frozen_bins_identity"          # a fraction record is admitted
    symbols, _ = pr.reference_symbols([0.01, 0.0100001, 0.05, 0.9, 0.0], ["OBSERVED"] * 5, frac, FRACTION)
    assert symbols.tolist() == [0, 1, 1, 2, 0]                                  # a value at a cut is in the lower bin
    other = bin_record("width", "other", (5.0, 20.0))
    assert pr.reference_symbols([5.0, 250.0, -3.0], ["OBSERVED"] * 3, other, OTHER)[0].tolist() == [0, 2, 0]
    count = bin_record("zones", "count", (2.0,))
    assert pr.reference_symbols([2.0, 3.0, 0.0], ["OBSERVED"] * 3, count, COUNT)[0].tolist() == [0, 1, 0]
    with pytest.raises(pr.SemanticSupportError):
        pr.reference_symbols([2.5], ["OBSERVED"], count, COUNT)                  # a malformed count is refused


def test_the_frozen_symbol_binds_the_full_frozen_predicate():
    frac, kind = RECORDS["size"], "frozen_bins_identity"
    assert pr.frozen_symbol(P("size", "in", (0.01, 0.05)), frac, kind) == {
        "bin": 1, "lower_open": 0.01, "upper_closed": 0.05, "snapped_cuts": [0.01, 0.05]}
    assert pr.frozen_symbol(SIZE, frac, kind) == {"bin": 2, "lower_open": 0.05, "upper_closed": None,
                                                  "snapped_cuts": [0.01, 0.05]}
    for misbound in (P("size", ">", 0.07), P("size", ">", 0.05, display_name="Extent"),
                     P("size", ">", 0.05, named_level="large")):
        with pytest.raises(pr.SemanticSupportError):
            pr.frozen_symbol(misbound, frac, kind)
    swapped = bin_record("size", "fraction", (0.02, 0.05))
    with pytest.raises(pr.SemanticSupportError):
        pr.frozen_symbol(P("size", "in", (0.01, 0.05)), swapped, kind)
    data, ids, ref = cases([("absent", 0.03, OBS0, ("OBSERVED", 0.03))])
    with pytest.raises(pr.SemanticSupportError):
        support(book(R((P("size", "in", (0.01, 0.05)),), 1, "L1")), data, ids, ref, {**RECORDS, "size": swapped})


def test_an_unbound_reference_kind_is_a_typed_refusal():
    categorical = {"kind": "other", "predicates": [P("view", "==", "PA").to_dict()]}
    with pytest.raises(pr.UnsupportedReferenceError) as err:
        pr.reference_kind(categorical, {"kind": "other", "dtype": "str", "unit": "none"})
    assert err.value.record is categorical
    frac = RECORDS["size"]
    tampered = {**frac, "predicates": list(reversed(frac["predicates"]))}
    for record, spec in ((frac, COUNT), ({**frac, "kind": "other"}, {**OTHER, "dtype": "int32"}),
                         ({"kind": "other", "predicates": []}, OTHER), (tampered, FRACTION),
                         (RECORDS["eff"], {**BOOL, "dtype": "int32"})):
        with pytest.raises(pr.UnsupportedReferenceError):
            pr.reference_kind(record, spec)


def test_two_antecedents_on_one_feature_keep_their_own_entries():
    rule = R((P("size", "<=", 0.01), P("size", ">", 0.05)), 1, "L1")              # legal, and never decides a row
    data, ids, ref = cases([("absent", x, OBS0, ("OBSERVED", x)) for x in (0.0, 0.03, 0.5)])
    f = entry(support(book(rule), data, ids, ref), 0, "size")
    assert f["n_decided"] == 0 and list(f["antecedents"]) == ["size <= 0.01", "size > 0.05"]
    assert [a["frozen_symbol"]["bin"] for a in f["antecedents"].values()] == [0, 2]
    assert all((a["n_comparable"], a["k_agree"], a["status"]) == (0, 0, "NE") for a in f["antecedents"].values())


def test_reference_rows_are_joined_by_sample_id_and_bad_id_lists_are_refused():
    rows = [("present", 0.5, OBS1, ("OBSERVED", 0.5)), ("present", 0.0, OBS0, ("OBSERVED", 0.0)),
            ("absent", 0.5, OBS0, ("OBSERVED", 0.5)), ("absent", 0.0, NA, NA)]
    data, ids, ref = cases(rows)
    rb = book(R((EFF,), 1, "L1"), R((SIZE,), 1, "L1"))
    out = support(rb, data, ids, ref)
    moved = pr.MeasuredReference(tuple(reversed(ids)), ref.names, ref.values[::-1], ref.states[::-1])
    assert support(rb, data, ids, moved) == out                                  # a reordered table is realigned
    relabelled = pr.MeasuredReference(tuple(reversed(ids)), ref.names, ref.values, ref.states)
    assert support(rb, data, ids, relabelled) != out     # values follow their ids (trusted here, not authenticated)
    with pytest.raises(pr.SemanticSupportError):
        pr.MeasuredReference((ids[0], *ids[:-1]), ref.names, ref.values, ref.states)   # duplicate reference ids
    for bad in ([ids[0], *ids[1:-1], ids[0]], [*ids[:-1], "s999"], ids[:-1]):     # duplicate, absent, short
        with pytest.raises(pr.SemanticSupportError):
            support(rb, data, bad, ref)


def test_missing_and_malformed_reference_input_differ():
    rec = RECORDS["eff"]
    symbols, observed = pr.reference_symbols([float("nan"), 1.0], ["NOT_APPLICABLE", "OBSERVED"], rec, BOOL)
    assert symbols.tolist() == [None, "present"] and observed.tolist() == [False, True]
    for values, states in (([float("nan")], ["OBSERVED"]), ([1.0], ["NOT_APPLICABLE"]), ([float("nan")], ["MAYBE"]),
                           ([0.5], ["OBSERVED"]), ([float("inf")], ["OBSERVED"])):
        with pytest.raises(pr.SemanticSupportError):
            pr.reference_symbols(values, states, rec, BOOL)


def test_companion_oracle_and_default_records_are_typed_and_serialize():
    rows = [("present", 0.0, OBS1, NA)] * 4 + [("present", 0.0, OBS0, NA)] * 2 + [("absent", 0.0, OBS0, NA)] * 3
    data, ids, ref = cases(rows)
    rb = book(R((EFF,), 1, "L1"))
    keep = np.array([True, True, True, False, True, False, True, True, False])
    kdata, kids = data[keep].reset_index(drop=True), [s for s, k in zip(ids, keep, strict=True) if k]
    companion = pr.certify(rb, kdata, np.ones(int(keep.sum()), dtype=int))
    out = support(companion, kdata, kids, ref, certified_ids=kids)
    assert out["n_rows"] == 6
    assert [r["n_decided"] for r in out["rules"]] == [c["matched"] for c in companion.certification] == [4, 2]
    with pytest.raises(pr.SemanticSupportError):
        support(companion, data, ids, ref, certified_ids=kids)                   # not the companion's own rows
    other = np.array([True, True, False, True, False, True, True, False, True])  # same counts [4, 2], other ids
    odata, oids = data[other].reset_index(drop=True), [s for s, k in zip(ids, other, strict=True) if k]
    assert [r["n_decided"] for r in support(rb, odata, oids, ref)["rules"]] == [4, 2]
    with pytest.raises(pr.SemanticSupportError):
        support(companion, odata, oids, ref, certified_ids=kids)                 # the wrong companion population
    assert out["rules"][-1]["semantic_support_by_feature"] == {}                 # the default rule
    oracle = support(book(R((EFF,), 1, "L1"), kind="oracle"), data, ids, ref, {}, {})
    assert entry(oracle, 0, "eff") == {"status": "NOT_APPLICABLE", "reason": "ANTECEDENTS_ARE_THE_REFERENCE",
                                       "n_decided": 6, "n_observed_reference": 6}
    for doc in (out, oracle):                                                    # no NaN, no numpy scalar
        plain = json.loads(json.dumps(pr._plain(doc), sort_keys=True, allow_nan=False))
        assert plain["rules"][-1]["semantic_support_by_feature"] == {}
    assert json.loads(json.dumps(oracle, allow_nan=False)) == oracle
    assert json.loads(json.dumps(out, allow_nan=False))["rules"][0]["semantic_support_by_feature"]["eff"][
        "antecedents"]["eff == present"]["agreement"] == 3 / 4


def test_the_diagnostic_never_changes_certification_tiers_rules_or_routes():
    rows = [("present", 0.5, OBS1, ("OBSERVED", 0.5))] * 12 + [("absent", 0.5, OBS0, ("OBSERVED", 0.5))] * 11
    data, ids, ref = cases(rows + [("absent", 0.0, OBS0, ("OBSERVED", 0.0))] * 5)
    rb = book(R((EFF,), 1, "L1"), R((SIZE,), 1, "L1"))
    y = np.array([1] * 12 + [1] * 8 + [0] * 3 + [0] * 5)
    cert = pr.certify(rb, data, y)
    before = (pr.render_json(cert), pr.render_markdown(cert), pr.route_frame(cert, data).to_dict())
    support(cert, data, ids, ref, certified_ids=ids)
    assert (pr.render_json(cert), pr.render_markdown(cert), pr.route_frame(cert, data).to_dict()) == before
    assert pr.render_json(pr.certify(rb, data, y)) == before[0]
    assert set(cert.certification[0]) == {"matched", "correct", "precision", "wilson_lb", "wilson_ub", "tier",
                                          "certified_minority", "certified_minority_status"}


def test_a_certified_rulebook_is_bound_to_its_exact_certification_population():
    data, ids, ref = cases([("present", 0.0, OBS1, NA), ("absent", 0.0, OBS0, NA)] * 2)
    rb = book(R((EFF,), 1, "L1"))
    first, second = data.iloc[:2].reset_index(drop=True), data.iloc[2:].reset_index(drop=True)
    cert = pr.certify(rb, first, np.array([1, 0]))                               # certified on s000, s001
    out = support(cert, first, ids[:2], ref, certified_ids=ids[:2])               # the matching binding
    assert [r["n_decided"] for r in out["rules"]] == [c["matched"] for c in cert.certification] == [1, 1]
    with pytest.raises(pr.SemanticSupportError):
        support(cert, first, ids[:2], ref)                                       # no binding
    with pytest.raises(pr.SemanticSupportError):
        support(cert, second, ids[2:], ref, certified_ids=ids[:2])               # same counts, other ids
    with pytest.raises(pr.SemanticSupportError):
        support(cert, first.iloc[::-1].reset_index(drop=True), ids[1::-1], ref, certified_ids=ids[:2])  # other order
    with pytest.raises(pr.SemanticSupportError):
        support(cert, first, ids[:2], ref, certified_ids=[0, 1])                 # ids are strings, never coerced
    for bad in (True, "1", 1.0, 1.5, -1, None):                                 # matched is a strict count
        forged = dataclasses.replace(cert, certification=({**cert.certification[0], "matched": bad},
                                                          cert.certification[1]))
        with pytest.raises(pr.SemanticSupportError):
            support(forged, first, ids[:2], ref, certified_ids=ids[:2])


def test_a_foreign_frozen_boolean_level_is_an_unsupported_record_not_disagreement():
    foreign = {"kind": "bool", "predicates": [P("eff", "==", "PA").to_dict()]}   # self-consistent, not a Boolean
    data, ids, ref = cases([("PA", 0.0, OBS1, NA), ("PA", 0.0, OBS0, NA)])
    with pytest.raises(pr.UnsupportedReferenceError) as err:
        support(book(R((P("eff", "==", "PA"),), 1, "L1")), data, ids, ref, {**RECORDS, "eff": foreign})
    assert err.value.record is foreign
    with pytest.raises(pr.UnsupportedReferenceError):
        pr.frozen_symbol(P("eff", "==", "PA"), foreign, "native_boolean")
    levels = [p.to_dict() for p in wedd.level_predicates("eff")]
    for predicates in ([*levels, P("eff", "==", "PA").to_dict()], [*levels, levels[0]], levels[::-1],
                       [levels[0], P("eff", "==", "uncertain", display_name="Effusion").to_dict(), levels[2]],
                       [levels[0], P("eff2", "==", "uncertain").to_dict(), levels[2]], []):
        record = {**RECORDS["eff"], "predicates": predicates}
        with pytest.raises(pr.UnsupportedReferenceError) as err:
            pr.reference_kind(record, BOOL)
        assert err.value.record is record
    measured = {"kind": "bool",
                "predicates": [p.to_dict() for p in wedd.level_predicates("eff", ("absent", "present"))]}
    assert pr.reference_kind(measured, BOOL) == "native_boolean"
    assert pr.frozen_symbol(EFF, measured, "native_boolean") == {"level": "present"}
    assert pr.frozen_symbol(P("eff", "==", "uncertain"), RECORDS["eff"], "native_boolean") == {"level": "uncertain"}


def test_malformed_cuts_and_measured_values_are_typed_refusals():
    frac = RECORDS["size"]
    for change in ({"snapped_cuts": ["invalid"]}, {"snapped_cuts": [0.05, 0.01]}, {"snapped_cuts": [0.01, math.inf]},
                   {"snapped_cuts": [True, 0.05]}, {"snapped_cuts": "0.01"}, {"predicates": "size"},
                   {"predicates": [*frac["predicates"][:2], {"feature": "size", "op": ">"}]}):
        record = {**frac, **change}
        with pytest.raises(pr.UnsupportedReferenceError) as err:
            pr.reference_kind(record, FRACTION)
        assert err.value.record is record
    for values, states in ((["invalid"], ["OBSERVED"]), ([True], ["OBSERVED"]), ([None], ["NOT_APPLICABLE"]),
                           ([[1.0]], ["OBSERVED"]), ([1.0], [1])):
        with pytest.raises(pr.SemanticSupportError):
            pr.reference_symbols(values, states, RECORDS["eff"], BOOL)
    for ids, values in ((("s0",), [["invalid"]]), ((0,), [[1.0]])):
        with pytest.raises(pr.SemanticSupportError):
            pr.MeasuredReference(ids, ("eff",), values, [["OBSERVED"]])


def test_unhashable_frozen_display_fields_are_typed_refusals():
    for feature, spec in (("eff", BOOL), ("size", FRACTION)):
        for key in ("display_name", "display_unit"):
            record = {**RECORDS[feature],
                      "predicates": [{**d, key: ["invalid"]} for d in RECORDS[feature]["predicates"]]}
            with pytest.raises(pr.UnsupportedReferenceError) as err:
                pr.reference_kind(record, spec)
            assert err.value.record is record


# ----------------------------------------------------------------------------- semantic support validation (P1)


def with_support(rulebook, out):
    """The certified rulebook with each record carrying its rule's recorded diagnostic (the later S16 merge)."""

    return dataclasses.replace(rulebook, certification=tuple(
        {**c, "semantic_support_by_feature": s["semantic_support_by_feature"]}
        for c, s in zip(rulebook.certification, out["rules"], strict=True)))


def supported():
    """A certified primary book, its diagnostic and the 14/20 boundary fixture (agreement exactly 0.70)."""

    refs = [OBS1] * 14 + [OBS0] * 6
    rows = [("present", 0.5, r, ("OBSERVED", 0.5)) for r in refs] + [("absent", 0.5, OBS0, ("OBSERVED", 0.5))] * 3
    data, ids, ref = cases(rows + [("absent", 0.0, NA, NA)] * 2)
    rb = book(R((EFF,), 1, "L1"), R((SIZE,), 1, "L1"))
    cert = pr.certify(rb, data, np.array([1] * 20 + [1, 1, 0] + [0, 0]))
    return cert, support(cert, data, ids, ref, certified_ids=ids)


def check(out, cert, i, entry=None, **kw):
    rule = cert.rules[i]
    context = "default" if rule.is_default else kw.pop("context", "rule")
    pr.check_semantic_support(out["rules"][i]["semantic_support_by_feature"] if entry is None else entry,
                              predicates=[p.to_dict() for p in rule.predicates],
                              matched=cert.certification[i]["matched"], context=context, **kw)


def test_recorded_support_passes_the_structural_check_in_both_serializations():
    cert, out = supported()
    for i in range(len(cert.rules)):
        check(out, cert, i)
        check(out, cert, i, pr._plain(out["rules"][i]["semantic_support_by_feature"]), serializer="plain")
    raw = out["rules"][0]["semantic_support_by_feature"]
    a = raw["eff"]["antecedents"]["eff == present"]
    assert (a["agreement"], a["flag_agreement_below_0_70"]) == (0.7, False)
    lb = a["wilson_lb"]
    assert pr._plain(lb) != lb                                   # the boundary interval needs more than 6 decimals
    with pytest.raises(pr.SemanticSupportError):
        check(out, cert, 0, pr._plain(raw))                      # a rounded copy is not the raw serialization
    with pytest.raises(pr.SemanticSupportError):
        check(out, cert, 0, raw, serializer="plain")             # and the raw copy is not the plain one


def mutated(entry, path, value):
    """A deep copy of ``entry`` with the value at ``path`` replaced (``...`` deletes the key)."""

    doc = json.loads(json.dumps(entry))
    node = doc
    for key in path[:-1]:
        node = node[key]
    if value is ...:
        del node[path[-1]]
    else:
        node[path[-1]] = value
    return doc


def test_the_structural_check_refuses_every_broken_field():
    cert, out = supported()
    raw = out["rules"][0]["semantic_support_by_feature"]
    f, a = ("eff",), ("eff", "antecedents", "eff == present")
    bad = [(f, ...), (("extra",), {}), ((*f, "unit"), ...), ((*f, "surplus"), 1), ((*a, "k_agree"), ...),
           ((*a, "predicate", "display_name"), "Effusion"), ((*f, "n_decided"), True), ((*f, "n_decided"), 19),
           ((*f, "n_reference_not_observed"), 1), ((*f, "reference_states_not_observed"), {"OBSERVED": 1}),
           ((*f, "reference_availability"), 0.5), ((*f, "reference_availability_status"), "NE"),
           ((*f, "reference_kind"), "frozen_bins_identity"), ((*a, "n_observed_unusable"), 1),
           ((*a, "observed_unusable_reasons"), {"SEAM_S1": 1}), ((*a, "k_agree"), 21), ((*a, "k_agree"), 13),
           ((*a, "agreement"), 0.69), ((*a, "agreement"), 1), ((*a, "wilson_lb"), None),
           ((*a, "flag_agreement_below_0_70"), True), ((*a, "flag_wilson_lb_below_0_50"), 1),
           ((*a, "status"), "NE"), ((*a, "frozen_symbol"), {"level": "absent"})]
    for path, value in bad:
        with pytest.raises(pr.SemanticSupportError):
            check(out, cert, 0, mutated(raw, path, value))
    with pytest.raises(pr.SemanticSupportError):
        pr.check_semantic_support(raw, predicates=[EFF.to_dict()], matched=19, context="rule")
    for matched in (True, "20", 20.0, -1):
        with pytest.raises(pr.SemanticSupportError):
            pr.check_semantic_support(raw, predicates=[EFF.to_dict()], matched=matched, context="rule")
    for predicates in ([], [{**EFF.to_dict(), "name": "renamed"}], [EFF.to_dict(), EFF.to_dict()], "eff == present",
                       [P("eff", "==", "present", display_name="Effusion").to_dict()],
                       [{**EFF.to_dict(), "display_name": ["unhashable"]}]):
        with pytest.raises(pr.SemanticSupportError):
            pr.check_semantic_support(raw, predicates=predicates, matched=20, context="rule")
    with pytest.raises(pr.SemanticSupportError):
        pr.check_semantic_support({**raw, 1: {}}, predicates=[EFF.to_dict()], matched=20, context="rule")


def test_typed_shapes_default_oracle_ne_and_out_of_scope_contexts():
    cert, out = supported()
    default = out["rules"][-1]["semantic_support_by_feature"]
    check(out, cert, len(cert.rules) - 1)
    with pytest.raises(pr.SemanticSupportError):
        pr.check_semantic_support({"eff": {}}, predicates=[], matched=2, context="default")
    pr.check_semantic_support(None, predicates=[], matched=0, context="out_of_scope")
    with pytest.raises(pr.SemanticSupportError):
        pr.check_semantic_support(default, predicates=[], matched=0, context="out_of_scope")
    with pytest.raises(pr.SemanticSupportError):
        pr.check_semantic_support(None, predicates=[EFF.to_dict()], matched=20, context="rule")   # field omitted
    for context, serializer in (("certified", "raw"), ("rule", "rounded")):
        with pytest.raises(pr.SemanticSupportError):
            pr.check_semantic_support({}, predicates=[], matched=0, context=context, serializer=serializer)
    data, ids, ref = cases([("present", 0.0, OBS1, NA)] * 3 + [("absent", 0.0, OBS0, NA)] * 2)
    oracle = support(book(R((EFF,), 1, "L1"), kind="oracle"), data, ids, ref, {}, {})
    entry = oracle["rules"][0]["semantic_support_by_feature"]
    pr.check_semantic_support(entry, predicates=[EFF.to_dict()], matched=3, context="oracle")
    for path, value in ((("eff", "agreement"), 1.0), (("eff", "n_decided"), 2), (("eff", "status"), "OK"),
                        (("eff", "n_observed_reference"), 4)):
        with pytest.raises(pr.SemanticSupportError):
            pr.check_semantic_support(mutated(entry, path, value), predicates=[EFF.to_dict()], matched=3,
                                      context="oracle")
    data, ids, ref = cases([("absent", 0.0, OBS0, ("OBSERVED", 0.0))] * 3)          # zero decided: NE throughout
    zero = support(book(R((SIZE,), 1, "L1")), data, ids, ref)["rules"][0]["semantic_support_by_feature"]
    pr.check_semantic_support(zero, predicates=[SIZE.to_dict()], matched=0, context="rule")
    with pytest.raises(pr.SemanticSupportError):
        pr.check_semantic_support(mutated(zero, ("size", "antecedents", "size > 0.05", "reason"),
                                          "NO_COMPARABLE_REFERENCE"), predicates=[SIZE.to_dict()], matched=0,
                                  context="rule")


def test_the_binding_check_separates_unbound_symbols_from_missing_data():
    _cert, out = supported()
    raw = out["rules"][0]["semantic_support_by_feature"]
    kw = {"predicates": [EFF.to_dict()], "matched": 20, "feature_specs": SPECS}
    pr.check_semantic_support_binding(raw, cut_records=RECORDS, **kw)
    pr.check_semantic_support_binding(pr._plain(raw), cut_records=RECORDS, serializer="plain", **kw)
    measured = {"kind": "bool", "predicates": [p.to_dict() for p in wedd.level_predicates("eff", ("absent",
                                                                                                    "present"))]}
    pr.check_semantic_support_binding(raw, cut_records={**RECORDS, "eff": measured}, **kw)   # same symbol, other list
    foreign = {"kind": "bool", "predicates": [P("eff", "==", "PA").to_dict()]}
    with pytest.raises(pr.UnsupportedReferenceError):
        pr.check_semantic_support_binding(raw, cut_records={**RECORDS, "eff": foreign}, **kw)
    with pytest.raises(pr.SemanticSupportError):
        pr.check_semantic_support_binding(raw, cut_records={}, **kw)
    with pytest.raises(pr.SemanticSupportError):
        pr.check_semantic_support_binding(raw, cut_records=RECORDS, predicates=[EFF.to_dict()], matched=20,
                                          feature_specs={"eff": {**BOOL, "unit": "flag"}})
    size = out["rules"][1]["semantic_support_by_feature"]
    kw = {"predicates": [SIZE.to_dict()], "matched": 3, "feature_specs": SPECS}
    pr.check_semantic_support_binding(size, cut_records=RECORDS, **kw)
    with pytest.raises(pr.SemanticSupportError):                                       # a swapped cut record
        pr.check_semantic_support_binding(size, cut_records={**RECORDS, "size": bin_record("size", "fraction",
                                                                                           (0.01, 0.07))}, **kw)
    data, ids, ref = cases([("present", 0.0, NA, NA)] * 4)                          # all missing is valid, not unbound
    missing = support(book(R((EFF,), 1, "L1")), data, ids, ref)["rules"][0]["semantic_support_by_feature"]
    pr.check_semantic_support_binding(missing, predicates=[EFF.to_dict()], matched=4, cut_records=RECORDS,
                                      feature_specs=SPECS)


def test_markdown_shows_the_recorded_diagnostic_only_when_present():
    cert, out = supported()
    plain_md, md = pr.render_markdown(cert), pr.render_markdown(with_support(cert, out))
    added = [ln for ln in md.split("\n") if ln.startswith("- Semantic support (diagnostic)")]
    assert "\n".join(ln for ln in md.split("\n") if ln not in added) == plain_md      # nothing else changes
    shown = [pr._fmt(pr._plain(x)) for k, n in ((14, 20), (3, 3)) for x in pr.wilson_interval(k, n)]
    assert added == [
        ("- Semantic support (diagnostic), eff == present: observed reference 20 of 20 decided (availability 1.000); "
         f"agreement 14/20 = 0.700, Wilson 95% {shown[0]}-{shown[1]}, agreement below 0.70: no, Wilson lower bound "
         "below 0.50: yes"),
        "- Semantic support (diagnostic), size > 0.05: observed reference 3 of 3 decided (availability 1.000); "
        f"agreement 3/3 = 1.000, Wilson 95% {shown[2]}-{shown[3]}, agreement below 0.70: no, Wilson lower bound "
        "below 0.50: " + ("yes" if pr.wilson_interval(3, 3)[0] < 0.5 else "no"),
        "- Semantic support (diagnostic): no antecedents (default rule)"]
    data, ids, ref = cases([("present", 0.0, NA, NA)] * 2 + [("absent", 0.0, OBS0, NA)])
    rb = book(R((EFF,), 1, "L1"))
    ne = pr.certify(rb, data, np.array([1, 1, 0]))
    ne_md = pr.render_markdown(with_support(ne, support(ne, data, ids, ref, certified_ids=ids)))
    assert ("- Semantic support (diagnostic), eff == present: observed reference 0 of 2 decided (availability "
            "0.000); agreement NE (NO_COMPARABLE_REFERENCE)") in ne_md
    orb = pr.certify(book(R((EFF,), 1, "L1"), kind="oracle"), data, np.array([1, 1, 0]))
    oracle_md = pr.render_markdown(with_support(orb, support(orb, data, ids, ref, {}, {}, certified_ids=ids)))
    assert ("- Semantic support (diagnostic), eff: NOT_APPLICABLE (ANTECEDENTS_ARE_THE_REFERENCE); decided 2, "
            "observed reference 0") in oracle_md
    assert pr.render_json(with_support(cert, out)) != pr.render_json(cert)              # carried by the JSON copy



def test_structure_refuses_impossible_reference_contracts_and_bin_shapes():
    cert, out = supported()
    raw = out["rules"][0]["semantic_support_by_feature"]
    for path, value in ((("eff", "dtype"), "float64"), (("eff", "record_kind"), "count")):
        with pytest.raises(pr.SemanticSupportError):
            check(out, cert, 0, mutated(raw, path, value))
    foreign = json.loads(json.dumps(raw))
    predicate = P("eff", "==", "PA").to_dict()
    antecedent = foreign["eff"]["antecedents"].pop(EFF.name)
    antecedent["predicate"], antecedent["frozen_symbol"] = predicate, {"level": "PA"}
    foreign["eff"]["antecedents"][predicate["name"]] = antecedent
    with pytest.raises(pr.SemanticSupportError):
        pr.check_semantic_support(foreign, predicates=[predicate], matched=20, context="rule")
    numeric = out["rules"][1]["semantic_support_by_feature"]
    for path, value in ((("size", "dtype"), "str"), (("size", "record_kind"), "categorical")):
        with pytest.raises(pr.SemanticSupportError):
            check(out, cert, 1, mutated(numeric, path, value))
    for cuts in ([0.01, math.inf], [0.05, 0.01], [0.01, 0.01]):
        symbol = {"bin": 0, "lower_open": None, "upper_closed": cuts[0], "snapped_cuts": cuts}
        malformed = mutated(numeric, ("size", "antecedents", SIZE.name, "frozen_symbol"), symbol)
        with pytest.raises(pr.SemanticSupportError):
            check(out, cert, 1, malformed)


def test_mixed_nested_keys_refuse_with_the_typed_error():
    cert, out = supported()
    raw = out["rules"][0]["semantic_support_by_feature"]
    with pytest.raises(pr.SemanticSupportError):
        check(out, cert, 0, mutated(raw, ("eff", 1), {}))
    oracle = {"eff": {"status": "NOT_APPLICABLE", "reason": pr.ANTECEDENTS_ARE_THE_REFERENCE,
                      "n_decided": 20, "n_observed_reference": 20, 1: {}}}
    with pytest.raises(pr.SemanticSupportError):
        pr.check_semantic_support(oracle, predicates=[EFF.to_dict()], matched=20, context="oracle")
