"""S19 results-record schema as read by S20 (draft ``cxr_audit.results_record/1``), on the synthetic record only."""

from __future__ import annotations

import copy
import json

import pytest
from conftest import blocked_mimic_f3, require_module

rr = require_module("cxr_audit.eval.results_record")


@pytest.fixture()
def record():
    return rr.synthetic_record()


def problems(record):
    with pytest.raises(rr.RecordError) as err:
        rr.validate(record, allow_synthetic=True)
    return str(err.value)


def test_synthetic_record_is_valid_only_where_synthetic_is_allowed(record):
    rr.validate(record, allow_synthetic=True)
    with pytest.raises(rr.RecordError, match="synthetic"):
        rr.validate(record)


def test_status_and_value_must_agree(record):
    bad = copy.deepcopy(record)
    bad["estimates"]["rho.cnxt_gap.s17.all.test"]["value"] = None
    assert "status OK needs a finite value" in problems(bad)
    bad = copy.deepcopy(record)
    bad["estimates"]["rho.cnxt_grid.s17.all.external_rsna"]["value"] = 0.2
    assert "must have a null value" in problems(bad)
    bad = copy.deepcopy(record)
    bad["estimates"]["rho.cnxt_grid.s17.all.external_rsna"]["reason"] = ""
    assert "needs a reason" in problems(bad)
    bad = copy.deepcopy(record)
    bad["estimates"]["rho.cnxt_gap.s17.all.test"]["value"] = float("nan")
    assert "finite" in problems(bad)


def test_h1_h2_decisions_follow_the_intervals_and_the_fixed_sequence(record):
    bad = copy.deepcopy(record)
    flip = {"accepted": "not_accepted", "not_accepted": "accepted", "NE": "accepted"}
    bad["tests"]["H1"]["decision"] = flip[bad["tests"]["H1"]["decision"]]
    assert "tests/H1" in problems(bad)
    bad = copy.deepcopy(record)
    bad["estimates"]["rho.cnxt_grid.s17.all.test"]["ci"].update(lower=0.2, upper=0.3)
    bad["tests"]["H1"]["decision"] = "accepted"
    bad["tests"]["H2"].update(tested=False, decision="not_tested")
    assert "fixed sequence" in problems(bad)


def test_references_artifacts_and_multiplicity_are_checked(record):
    bad = copy.deepcopy(record)
    bad["rulebooks"]["cnxt_grid.Y_pcgr_core.s17.d_model"]["routes"]["test"]["certified"]["coverage"] = "nope"
    assert "'nope' not in estimates" in problems(bad)
    bad = copy.deepcopy(record)
    bad["artifacts"]["s17_test"]["path"] = "/abs/path.json"
    assert "relative POSIX path" in problems(bad)
    bad = copy.deepcopy(record)
    bad["multiplicity"]["F6"]["members"].append("rho.cnxt_grid.s17.all.external_rsna")
    bad["multiplicity"]["F6"]["adjusted"]["rho.cnxt_grid.s17.all.external_rsna"] = None
    bad["multiplicity"]["F6"]["rejected"]["rho.cnxt_grid.s17.all.external_rsna"] = True
    assert "cannot be rejected" in problems(bad)


def test_rulebook_order_default_and_minority_label(record):
    book = "cnxt_grid.Y_pcgr_core.s17.d_model"
    bad = copy.deepcopy(record)
    bad["rulebooks"][book]["rules"][0]["is_default"] = True
    assert "exactly the last rule is the default rule" in problems(bad)
    bad = copy.deepcopy(record)
    bad["rulebooks"][book]["rules"][0]["certified_minority"] = True        # a CERTIFIED negative rule
    assert "E34" in problems(bad)


def test_display_resolves_prints_status_and_flags_missing(record):
    eid = "rho.cnxt_grid.s17.all.test"
    value = record["estimates"][eid]["value"]
    assert rr.display(record, rr.pointer("estimates", eid, "value")) == f"{value:.3f}"
    assert rr.display(record, rr.pointer("estimates", "rho.cnxt_grid.s17.all.external_mimic", "value")) \
        == "BLOCKED_DATA_ACCESS"
    assert rr.display(record, "/estimates/absent/value") == "[MISSING: /estimates/absent/value]"
    assert rr.display(record, rr.pointer("rulebooks", "cnxt_grid.Y_pcgr_core.s17.d_model", "rules", 0, "position")) \
        == "1"
    assert rr.display_p(record, eid) == "p < 1/2000"                       # p = 0 (A7 record §4.2)


def test_hash_is_canonical_and_load_round_trips(tmp_path, record):
    shuffled = json.loads(json.dumps(record, sort_keys=False))
    shuffled = dict(reversed(list(shuffled.items())))
    assert rr.record_sha256(shuffled) == rr.record_sha256(record)
    path = tmp_path / "RESULTS_RECORD.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    assert rr.load(path, allow_synthetic=True) == record
    with pytest.raises(rr.RecordError):
        rr.load(path)


# --- Codex review of 8eb71c6, finding 6: independent negative fixtures ------------------------------------------------

def test_the_valid_fixture_is_internally_consistent(record):
    book = record["rulebooks"]["cnxt_grid.Y_pcgr_core.s17.d_model"]
    assert [r["tier"] for r in book["rules"]] == ["CERTIFIED", "PROVISIONAL", "UNCERTIFIED"]
    assert all(r["validation"]["wilson_lb"] is not None for r in book["rules"])
    assert record["run"]["bootstrap"] == rr.frozen_bootstrap()


@pytest.mark.parametrize(("edit", "message"), [
    (lambda e: e["ci"].update(level=1.5), "ci level"),
    (lambda e: e["ci"].update(n_valid=-1), "n_valid <= replicates"),
    (lambda e: e["ci"].update(replicates=0), "n_valid <= replicates"),
    (lambda e: e["ci"].update(n_valid=1000), "valid replicates"),          # a failed bootstrap with finite bounds
    (lambda e: e["ci"].update(method=""), "method"),
    (lambda e: e.update(source=None), "source must be an object"),
    (lambda e: e["source"].update(pointer="no-slash"), "JSON pointer"),
    (lambda e: e.update(n=[]), "n must be"),
    (lambda e: e.update(n={"patients": -3}), "n must be"),
])
def test_invalid_interval_source_and_count_fields_are_refused(record, edit, message):
    edit(record["estimates"]["rho.cnxt_grid.s17.all.test"])
    assert message in problems(record)


def test_a_failed_bootstrap_stays_ne_and_never_prints_a_p_threshold(record):
    eid = "rho.cnxt_grid.s17.all.test"
    est = record["estimates"][eid]
    est.update(status="NE", value=None, reason="bootstrap_failed", p_value=None, p_value_status=None)
    est["ci"].update(lower=None, upper=None, n_valid=1000)
    assert rr.display_p(record, eid) == "NE"
    est["ci"]["n_valid"] = -1
    assert rr.display_p(record, eid) == "NE"                               # never "p < 1/-1"
    est.update(status="OK", value=0.2, p_value=0.0, p_value_status="PROPOSED")
    assert "valid bootstrap interval" in problems(record)


def test_the_bootstrap_identity_is_the_frozen_one(record):
    record["run"]["bootstrap"]["seed"] = 1
    assert "frozen bootstrap identity" in problems(record)


@pytest.mark.parametrize(("edit", "message"), [
    (lambda f: f.update(q=-0.5), "prescribed 0.05"),
    (lambda f: f["adjusted"].update({k: 2.0 for k in f["adjusted"]}), "adjusted p-value"),
    (lambda f: f["rejected"].update({k: "yes" for k in f["rejected"]}), "Boolean"),
    (lambda f: f["rejected"].update({k: not v for k, v in f["rejected"].items()}), "Boolean"),
    (lambda f: f.update(ne_rule="dropped"), "ne_rule"),
    (lambda f: f.update(blocked_rule="dropped"), "blocked_rule"),
    (lambda f: f.pop("blocked_rule"), "blocked_rule"),
])
def test_multiplicity_needs_the_prescribed_q_and_recomputed_adjustments(record, edit, message):
    edit(record["multiplicity"]["F8"])
    assert message in problems(record)


def test_a_multiplicity_member_must_belong_to_its_family(record):
    record["multiplicity"]["F8"]["members"].append("rho.cnxt_grid.s17.all.test")
    record["multiplicity"]["F8"]["adjusted"]["rho.cnxt_grid.s17.all.test"] = 0.0
    record["multiplicity"]["F8"]["rejected"]["rho.cnxt_grid.s17.all.test"] = True
    assert "belongs to family 'F6'" in problems(record)


def test_h1_is_bound_to_its_prespecified_estimate(record):
    """Codex's 01:24 probe: H1 pointed at rho(cnxt_gap) with decisions recomputed from that interval."""

    gap = "rho.cnxt_gap.s17.all.test"
    record["tests"]["H1"]["estimate"] = gap
    decision = rr._decision(record["estimates"][gap], rr.H1_THRESHOLD)
    record["tests"]["H1"]["decision"] = decision
    record["tests"]["H2"].update(tested=decision == "accepted", decision=rr._decision(
        record["estimates"]["delta_rho.cnxt_grid-cnxt_gap.s17.all.test"], 0.0) if decision == "accepted"
        else "not_tested")
    assert "tests/H1 (prespecified)" in problems(record)


BOOK = "cnxt_grid.Y_pcgr_core.s17.d_model"


def test_zero_support_certified_evidence_is_refused(record):
    rule = record["rulebooks"][BOOK]["rules"][0]
    rule["validation"].update(matched=0, correct=0, precision=1.0, wilson_lb=1.0, wilson_ub=1.0)
    text = problems(record)
    assert "disagree with 0 correct of 0 matched" in text and "disagrees with its validation evidence" in text


def test_tiers_minority_labels_and_rates_follow_the_recorded_counts(record):
    bad = copy.deepcopy(record)
    bad["rulebooks"][BOOK]["rules"][1]["tier"] = "CERTIFIED"
    bad["rulebooks"][BOOK]["counts"]["tiers"] = {"CERTIFIED": 2, "UNCERTIFIED": 1}
    assert "tier 'CERTIFIED' disagrees" in problems(bad)
    bad = copy.deepcopy(record)
    bad["rulebooks"][BOOK]["rules"][1]["certified_minority"] = False         # eligible under E34
    assert "CERTIFIED-minority label disagrees" in problems(bad)
    bad = copy.deepcopy(record)
    bad["rulebooks"][BOOK]["rules"][0]["validation"]["wilson_lb"] = 0.99
    assert "Wilson bounds disagree" in problems(bad)


def test_summary_counts_are_derived_from_the_rules(record):
    record["rulebooks"][BOOK]["counts"].update(n_rules=999, tiers={"CERTIFIED": 999})
    text = problems(record)
    assert "n_rules 999" in text and "counts: tiers" in text


def test_the_primary_rulebook_identity_is_prescribed(record):
    book = record["rulebooks"].pop(BOOK)
    book.update(head="Y_aux_effusion", seed=42)
    record["rulebooks"]["cnxt_grid.Y_aux_effusion.s42.d_model"] = book
    text = problems(record)
    assert "the primary rulebook is" in text and "does not fit role 'primary'" in text


def test_a_rulebook_id_must_name_its_own_book(record):
    record["rulebooks"]["cnxt_grid.Y_pcgr_core.s17.label"] = record["rulebooks"].pop(BOOK)
    assert "<cell>.<head>.s<seed>.<kind>" in problems(record)


def test_rule_route_and_baseline_references_are_bound_to_their_coordinates(record):
    bad = copy.deepcopy(record)
    bad["rulebooks"][BOOK]["routes"]["test"]["certified"]["coverage"] = "auroc.cnxt_grid.s17.Y_pcgr_core.test"
    assert "is not the declared" in problems(bad)
    bad = copy.deepcopy(record)
    bad["rulebooks"][BOOK]["baselines"]["cart"]["fidelity"] = "fidelity.one_r.s17.Y_pcgr_core.test"
    assert "is not the declared {'feature': 'cart'}" in problems(bad)
    bad = copy.deepcopy(record)
    bad["rulebooks"][BOOK]["rules"][0]["test"]["coverage"] = "rho.cnxt_gap.s17.all.test"
    assert "rules/0/test: estimate" in problems(bad)


@pytest.mark.parametrize("path", ["__PIXTRA_DRIVE_ROOT_82179DA17054__/outside.json", "rules/a.json:stream", "//server/share/a.json", "rules/../a.json",
                                  "rules\\a.json", "rules//a.json", "./rules/a.json"])
def test_artifact_paths_reject_drive_unc_stream_and_parent_parts(record, path):
    record["artifacts"]["s17_test"]["path"] = path
    assert "relative POSIX path" in problems(record)


# --- finding 5 (Codex review of c37f994): required BH memberships --------------------------------------------------

def _drop_member(family, eid):
    family["members"].remove(eid)
    family["adjusted"].pop(eid)
    family["rejected"].pop(eid)


def _rebh(record, fam):
    entry = record["multiplicity"][fam]
    entry["adjusted"], entry["rejected"] = rr.bh_family(record, fam, entry["members"])


def test_the_synthetic_record_holds_every_prespecified_family():
    record = rr.synthetic_record()
    rr.validate(record, allow_synthetic=True)
    assert set(record["multiplicity"]) == set(rr.FAMILIES)
    assert len(record["multiplicity"]["F6"]["members"]) == 5 and len(record["multiplicity"]["F7"]["members"]) == 4


def test_removing_a_whole_family_is_refused(record):
    del record["multiplicity"]["F6"]                                      # Codex's reproduction
    out = problems(record)
    assert "prespecified family F6 is missing" in out and "declares family F6 but is not one of its members" in out


@pytest.mark.parametrize(("fam", "eid"), [("F6", "delta_rho.cnxt_grid-rn50_grid.s17.all.test"),
                                          ("F6", "rho.cnxt_grid.s17.all.test"),
                                          ("F7", "crossfit_optimism.rn50_gap.s17.all.test"),
                                          ("F8", "decision_span_r2.cnxt_gap.s17.Y_pcgr_core.test")])
def test_an_omitted_member_is_refused(record, fam, eid):
    _drop_member(record["multiplicity"][fam], eid)
    _rebh(record, fam)
    out = problems(record)
    assert "members must be exactly the required" in out and f"estimates/{eid}: declares family {fam}" in out


def test_a_member_reassigned_to_another_family_is_refused(record):
    eid = "decision_span_r2.rn50_grid.s17.Y_pcgr_core.test"
    _drop_member(record["multiplicity"]["F8"], eid)
    record["multiplicity"]["F7"]["members"].append(eid)
    record["estimates"][eid]["family"] = "F7"
    _rebh(record, "F7")
    _rebh(record, "F8")
    out = problems(record)
    assert "multiplicity/F8: members must be exactly" in out and "multiplicity/F7: members must be exactly" in out
    assert "is not the declared" in out or "not in scope" in out


def test_an_ne_member_stays_in_its_family(record):
    eid = "interaction_rho.factorial.s17.all.test"
    record["estimates"][eid].update(status="NE", value=None, ci=None, p_value=None, reason="too_few_valid_replicates")
    _rebh(record, "F6")
    rr.validate(record, allow_synthetic=True)                             # counted as p = 1, never rejected
    assert record["multiplicity"]["F6"]["adjusted"][eid] is None and record["multiplicity"]["F6"]["rejected"][eid] is False
    _drop_member(record["multiplicity"]["F6"], eid)
    assert "members must be exactly the required 5" in problems(record)


def test_a_derived_family_needs_its_estimates_or_a_typed_absence(record):
    record["multiplicity"]["F1"] = {"members": [], "q": rr.BH_Q, "ne_rule": rr.NE_RULE, "adjusted": {}, "rejected": {}}
    assert "needs a non-OK status, a reason and no members" in problems(record)
    record["multiplicity"]["F1"] = {"status": "DEFERRED", "reason": "producer pending", "members": []}
    estimates = record["estimates"]
    estimates["per_feature.ridge_vs_mean.cnxt_grid.s17.all.test.box_union_fraction"] = {
        **estimates["per_feature.mae.cnxt_grid.s17.all.test.box_union_fraction"],
        "estimand": "per_feature.ridge_vs_mean", "family": "F1", "p_value": 0.01, "p_value_status": "PROPOSED"}
    out = problems(record)
    assert "multiplicity/F1: members must be exactly the required 1" in out


# --- stream-2 review of 435d1c6, finding 5: F1-F5 bound to seed 17, the family partition and eligible targets -------

RVM = "per_feature.ridge_vs_mean"


def _comparison(record, eid, *, family="F1", p=0.01, **coords):
    base = record["estimates"]["per_feature.mae.cnxt_grid.s17.all.test.box_union_fraction"]
    record["estimates"][eid] = {**copy.deepcopy(base), "estimand": RVM, "family": family, "p_value": p,
                                "p_value_status": "PROPOSED" if p is not None else None, **coords}


def _f1(record, members):
    record["multiplicity"]["F1"] = {"q": rr.BH_Q, "members": list(members), "ne_rule": rr.NE_RULE,
                                    "blocked_rule": rr.BLOCKED_RULE, "adjusted": {}, "rejected": {}}
    _rebh(record, "F1")


def test_an_in_scope_comparison_is_a_required_member(record):
    record["eligible_targets"]["by_cell"] = {cell: [] for cell in rr.FACTORIAL} | {"cnxt_grid": ["box_union_fraction"]}
    eid = f"{RVM}.cnxt_grid.s17.all.test.box_union_fraction"
    _comparison(record, eid)
    _f1(record, [eid])
    rr.validate(record, allow_synthetic=True)
    assert rr.required_members(record)["F1"] == [eid]


@pytest.mark.parametrize("coords", [{"seed": 23}, {"partition": "validation_select"}, {"cell": "rn50_gap_v3ref"},
                                    {"partition": "external_rsna"}, {"feature": "box_band_count"}])
def test_a_comparison_outside_the_prespecified_coordinates_never_enters_f1(record, coords):
    eid = f"{RVM}.out_of_scope"
    _comparison(record, eid, **coords)                                    # stream 2's probe B: seed 23, validation
    _f1(record, [eid])
    out = problems(record)
    assert f"estimates/{eid}: declares family F1 outside its prespecified coordinates" in out
    assert "lies in the family's scope, so the family needs a non-OK status" in out
    assert rr.required_members(record)["F1"] == []


def test_a_descriptive_comparison_carries_no_p_value(record):
    eid = f"{RVM}.cnxt_grid.s23.all.test.box_union_fraction"
    _comparison(record, eid, family=None, seed=23)
    assert f"estimates/{eid}: a p-value outside every prespecified family" in problems(record)
    record["estimates"][eid].update(p_value=None, p_value_status=None)
    rr.validate(record, allow_synthetic=True)                           # seed variance stays descriptive
    record["estimates"]["auroc.cnxt_gap.s17.Y_pcgr_core.test"].update(p_value=0.2, p_value_status="PROPOSED")
    assert "auroc.cnxt_gap.s17.Y_pcgr_core.test: a p-value outside every" in problems(record)


def test_f3_is_bound_to_the_external_partitions(record):
    eid = "per_feature.external_transport.cnxt_grid.s17.all.external_rsna.box_union_fraction"
    _comparison(record, eid, family="F3", estimand="per_feature.external_transport", partition="external_rsna")
    record["multiplicity"]["F3"] = {"q": rr.BH_Q, "members": [eid], "ne_rule": rr.NE_RULE,
                                    "blocked_rule": rr.BLOCKED_RULE, "adjusted": {}, "rejected": {}}
    _rebh(record, "F3")
    assert "multiplicity/F3: PENDING_EXPECTED_SCOPE" in problems(record)       # Codex review of 4ce663c, finding 4
    record["estimates"][eid]["partition"] = "test"
    assert "declares family F3 outside its prespecified coordinates" in problems(record)


def test_two_members_comparing_the_same_target_are_refused(record):
    first, second = f"{RVM}.cnxt_grid.s17.all.test.box_union_fraction", f"{RVM}.cnxt_grid.s17.all.test.again"
    _comparison(record, first)
    _comparison(record, second)
    _f1(record, [first, second])
    assert "compare the same cell, target and partition" in problems(record)


@pytest.mark.parametrize(("edit", "message"), [
    (lambda e: e["by_cell"].pop("rn50_gap"), "by_cell needs"),
    (lambda e: e["by_cell"].update(cnxt_grid=["box_union_fraction", "box_union_fraction"]), "by_cell needs"),
    (lambda e: e["by_cell"].update(rn50_gap_v3ref=[]), "by_cell needs"),
    (lambda e: e["source"].update(artifact="not_listed"), "source needs"),
    (lambda e: e.pop("source"), "source needs"),
])
def test_the_eligible_targets_must_be_complete_and_sourced(record, edit, message):
    edit(record["eligible_targets"])
    assert f"eligible_targets: {message}" in problems(record)


# --- Codex review of 435d1c6, finding 6: estimand domains and registered interval methods ----------------------------

def _set(record, eid, value, lo, hi):
    record["estimates"][eid].update(value=value)
    record["estimates"][eid]["ci"].update(lower=lo, upper=hi)


@pytest.mark.parametrize(("eid", "value", "lo", "hi"), [
    ("coverage.cnxt_grid.s17.Y_pcgr_core.test.certified", -0.1, -0.2, -0.05),     # Codex's probe
    ("fidelity.cnxt_grid.s17.Y_pcgr_core.test.overall", 1.2, 1.1, 1.3),            # Codex's probe
    ("rho.cnxt_gap.s17.all.test", 1.2, 1.05, 1.4),                                 # a skill score above 1
    ("per_feature.mae.cnxt_grid.s17.all.test.box_centroid_x", -0.01, -0.02, 0.0),  # a negative error
])
def test_an_impossible_value_or_interval_is_refused(record, eid, value, lo, hi):
    _set(record, eid, value, lo, hi)
    out = problems(record)
    assert f"estimates/{eid}: value {value!r} lies outside the domain" in out
    assert f"estimates/{eid}: interval [{lo}, {hi}] leaves the domain" in out


def test_an_interval_may_not_leave_the_domain_even_around_a_valid_value(record):
    _set(record, "auroc.cnxt_gap.s17.Y_pcgr_core.test", 0.99, 0.97, 1.01)
    assert "interval [0.97, 1.01] leaves the domain (0.0, 1.0) of auroc" in problems(record)


def test_boundary_values_and_legitimate_negative_contrasts_are_valid(record):
    _set(record, "coverage.cnxt_grid.s17.Y_pcgr_core.test.default", 0.0, 0.0, 0.0)
    _set(record, "fidelity.cnxt_grid.s17.Y_pcgr_core.test.certified", 1.0, 0.98, 1.0)
    _set(record, "rho.cnxt_gap.s17.all.test", -0.3, -0.5, -0.1)                     # worse than the mean baseline
    _set(record, "delta_rho.cnxt_grid-rn50_grid.s17.all.test", -0.4, -0.6, -0.2)    # a signed contrast
    _set(record, "crossfit_optimism.rn50_gap.s17.all.test", -1.5, -2.5, -0.5)       # unbounded, signed
    rr.validate(record, allow_synthetic=True)


def test_an_unregistered_estimand_or_interval_method_is_refused(record):
    record["estimates"]["rho.cnxt_grid.s17.all.test"]["ci"]["method"] = "SYNTHETIC_UNREGISTERED_METHOD"
    assert "ci method 'SYNTHETIC_UNREGISTERED_METHOD' is not a registered interval method" in problems(record)
    record = rr.synthetic_record()
    record["estimates"]["auroc.cnxt_gap.s17.Y_pcgr_core.test"]["estimand"] = "made_up_rate"
    assert "estimand 'made_up_rate' has no registered domain" in problems(record)


def test_a_count_estimate_is_a_non_negative_integer(record):
    eid = "auroc.cnxt_gap.s17.Y_pcgr_core.test"
    record["estimates"][eid].update(estimand="count", value=3.5, ci=None)
    assert "lies outside the domain count of count" in problems(record)
    record["estimates"][eid]["value"] = 4
    rr.validate(record, allow_synthetic=True)


# --- Codex review of e766f86, finding 4: every expected comparison is accounted for -----------------------------------

TARGETS = ["box_union_fraction", "box_centroid_x"]


def _declared(record, ids):
    return {"source": {"stage": "S19", "artifact": next(iter(record["artifacts"])), "pointer": "/expected"},
            "members": list(ids)}


def _complete_f1(record):
    """Codex's control: two eligible targets in each factorial cell and the eight F1 comparisons."""

    record["eligible_targets"]["by_cell"] = {cell: list(TARGETS) for cell in rr.FACTORIAL}
    members = []
    for cell in rr.FACTORIAL:
        for feature in TARGETS:
            eid = f"{RVM}.{cell}.s17.all.test.{feature}"
            _comparison(record, eid, cell=cell, feature=feature)
            members.append(eid)
    _f1(record, members)
    return members


def test_a_removed_eligible_comparison_is_refused_even_with_bh_recomputed(record):
    members = _complete_f1(record)
    rr.validate(record, allow_synthetic=True)
    removed = f"{RVM}.cnxt_grid.s17.all.test.box_centroid_x"                     # Codex's family-omission probe
    record["estimates"].pop(removed)
    _f1(record, [eid for eid in members if eid != removed])                      # seven members, BH recomputed
    assert len(record["multiplicity"]["F1"]["members"]) == 7 and removed not in rr.required_members(record)["F1"]
    out = problems(record)
    assert "multiplicity/F1: the eligible comparisons [('cnxt_grid', 'box_centroid_x', 'test')]" in out
    assert "have no estimate and no typed NE/absence row" in out


def test_a_typed_ne_row_accounts_for_an_eligible_comparison(record):
    members = _complete_f1(record)
    ne = f"{RVM}.cnxt_grid.s17.all.test.box_centroid_x"
    record["estimates"][ne].update(status="NE", value=None, ci=None, p_value=None, p_value_status=None,
                                   reason="too_few_valid_replicates")
    _f1(record, members)                                                         # still eight members; p = 1 for NE
    rr.validate(record, allow_synthetic=True)
    assert record["multiplicity"]["F1"]["rejected"][ne] is False
    record["estimates"][ne].pop("reason")
    assert f"estimates/{ne}: status NE needs a reason" in problems(record)


def test_a_wholly_absent_family_keeps_its_typed_absence_but_never_a_declared_list_for_f1(record):
    record["eligible_targets"]["by_cell"] = {cell: list(TARGETS) for cell in rr.FACTORIAL}
    rr.validate(record, allow_synthetic=True)                                    # F1 DEFERRED with a reason
    record["multiplicity"]["F1"]["expected"] = _declared(record, [])
    assert "the expected comparisons of F1 come from eligible_targets" in problems(record)


def _f3(record, eids, *, expected=True):
    for eid in eids:
        _comparison(record, eid, family="F3", estimand="per_feature.external_transport", partition="external_rsna",
                    feature=eid.rsplit(".", 1)[1])
    record["multiplicity"]["F3"] = {"q": rr.BH_Q, "members": list(eids), "ne_rule": rr.NE_RULE,
                                    "blocked_rule": rr.BLOCKED_RULE, "adjusted": {}, "rejected": {}}
    if expected:
        record["multiplicity"]["F3"]["expected"] = _declared(record, eids)
    _rebh(record, "F3")


F3_IDS = [f"per_feature.external_transport.cnxt_grid.s17.all.external_rsna.{f}" for f in ("box_union_fraction",
                                                                                          "box_centroid_x")]


@pytest.mark.parametrize("expected", [True, False])
def test_an_executed_f3_is_refused_until_the_s19_producer_binds_its_scope(record, expected):
    """Codex review of 4ce663c, finding 4: a self-declared expected list is not omission-proof (Codex's probe narrowed
    estimate, member and declared list together), so an executed F3 is refused whatever it declares."""

    record["eligible_targets"]["by_cell"]["cnxt_grid"] = list(TARGETS)
    _f3(record, F3_IDS, expected=expected)
    assert "multiplicity/F3: PENDING_EXPECTED_SCOPE" in problems(record)
    narrowed = copy.deepcopy(record)                                             # Codex's narrowed family
    narrowed["estimates"].pop(F3_IDS[1])
    narrowed["multiplicity"]["F3"].update(members=[F3_IDS[0]], adjusted={}, rejected={})
    if expected:
        narrowed["multiplicity"]["F3"]["expected"]["members"] = [F3_IDS[0]]
    _rebh(narrowed, "F3")
    assert "multiplicity/F3: PENDING_EXPECTED_SCOPE" in problems(narrowed)


@pytest.mark.parametrize("fam", ["F3", "F4", "F5"])
def test_an_unexecuted_f3_f5_keeps_its_typed_absence_but_never_a_declared_list(record, fam):
    rr.validate(record, allow_synthetic=True)                                    # DEFERRED with a reason
    record["multiplicity"][fam]["expected"] = _declared(record, [])
    assert f"multiplicity/{fam}: PENDING_EXPECTED_SCOPE" in problems(record)


# --- PI decision A7-SCI-20261020-1521: planned MIMIC comparisons blocked by data access stay in F3 -------------------

def only_pending_scope(record):
    """The blocked-member rule holds and the one remaining problem is the F3 expected-scope hold, which stays until the
    S19 producer binds the scope (Codex review of 4ce663c, finding 4)."""

    return problems(record).startswith(f"1 problem(s): multiplicity/F3: {rr.PENDING_EXPECTED_SCOPE}")


def test_blocked_members_count_in_f3_mimic_and_publish_no_q_value_or_decision(record):
    available, blocked = blocked_mimic_f3(record)
    f3 = record["multiplicity"]["F3"]
    assert only_pending_scope(record)
    assert all(f3["adjusted"][eid] is None and f3["rejected"][eid] is None for eid in blocked)
    # SPEC §13.3: F3-RSNA is its own family, m = 2: 0.01 * 2 / 1 and 0.03 * 2 / 2; 0.01 <= 0.025 and 0.03 <= 0.05
    assert f3["adjusted"][available[0]] == pytest.approx(0.02) and f3["adjusted"][available[1]] == pytest.approx(0.03)
    assert f3["rejected"] == {available[0]: True, available[1]: True, **{eid: None for eid in blocked}}


def test_an_adjustment_pooled_over_f3_rsna_and_f3_mimic_is_refused(record):
    available, _ = blocked_mimic_f3(record)
    f3 = record["multiplicity"]["F3"]
    f3["adjusted"].update({available[0]: 0.04, available[1]: 0.06})     # BH over all 4 F3 members at once
    f3["rejected"].update({available[0]: True, available[1]: False})
    out = problems(record)
    assert f"adjusted p-value of {available[0]} must be 0.02" in out and "(every member counts in m)" in out
    assert f"the decision on {available[1]} must be the Boolean True" in out


def _mimic_state(record, available, blocked, state):
    """Put the F3 MIMIC members of ``blocked_mimic_f3`` in ``state``: ``"blocked"`` (as built), ``"ne"``, or OK at the
    synthetic p-values ``state`` (a pair), each copied from its RSNA twin so it meets every other schema requirement.
    NE or OK MIMIC follows an accepted S18, so the MIMIC component is OK and the record's other MIMIC estimate a typed
    NE. The values are synthetic draws, never results."""

    if state == "blocked":
        return
    other = "rho.cnxt_grid.s17.all.external_mimic"
    record["components"]["mimic"] = {"status": "OK", "estimates": [other, *blocked]}
    record["estimates"][other].update(status="NE", reason="too_few_valid_replicates")
    for k, (rsna, mimic) in enumerate(zip(available, blocked, strict=True)):
        est = {**copy.deepcopy(record["estimates"][rsna]), "partition": "external_mimic"}
        if state == "ne":
            est.update(status="NE", value=None, ci=None, p_value=None, p_value_status=None,
                       reason="too_few_valid_replicates")
        else:
            est.update(p_value=state[k])
        record["estimates"][mimic] = est
    _rebh(record, "F3")


@pytest.mark.parametrize("state", ["blocked", "ne", (0.001, 0.002), (0.9, 0.99)],
                         ids=["blocked", "ne", "available_low", "available_high"])
def test_mimic_availability_cannot_change_the_f3_rsna_result(record, state):
    available, blocked = blocked_mimic_f3(record)
    _mimic_state(record, available, blocked, state)
    f3 = record["multiplicity"]["F3"]
    assert only_pending_scope(record)                                   # reaches the numbers; the scope hold stays
    assert {eid: f3["adjusted"][eid] for eid in available} == pytest.approx({available[0]: 0.02, available[1]: 0.03})
    assert {eid: f3["rejected"][eid] for eid in available} == {available[0]: True, available[1]: True}
    assert rr.bh_publication(record, available) == ({eid: f3["adjusted"][eid] for eid in available},
                                                    {eid: f3["rejected"][eid] for eid in available})
    pooled, _ = rr.bh_publication(record, available + blocked)          # the refused pooling moves RSNA in every state
    assert pooled[available[0]] != pytest.approx(0.02)


@pytest.mark.parametrize("rsna", [(0.01, 0.03), (0.5, 0.6), None])
def test_rsna_cannot_change_the_f3_mimic_result(record, rsna):
    available, blocked = blocked_mimic_f3(record)
    _mimic_state(record, available, blocked, (0.02, 0.04))
    for k, eid in enumerate(available):
        if rsna is None:
            record["estimates"][eid].update(status="NE", value=None, ci=None, p_value=None, p_value_status=None,
                                            reason="too_few_valid_replicates")
        else:
            record["estimates"][eid]["p_value"] = rsna[k]
    _rebh(record, "F3")
    f3 = record["multiplicity"]["F3"]
    assert only_pending_scope(record)
    # F3-MIMIC m = 2: 0.02 * 2 / 1 and 0.04 * 2 / 2, both 0.04; 0.02 <= 0.025 and 0.04 <= 0.05, whatever RSNA holds
    assert {eid: f3["adjusted"][eid] for eid in blocked} == pytest.approx({blocked[0]: 0.04, blocked[1]: 0.04})
    assert {eid: f3["rejected"][eid] for eid in blocked} == {blocked[0]: True, blocked[1]: True}


def test_every_member_counts_in_its_own_sub_family_m(record):
    available, blocked = blocked_mimic_f3(record)
    _mimic_state(record, available, blocked, (0.02, 0.04))
    record["estimates"][blocked[1]].update(status="NE", value=None, ci=None, p_value=None, p_value_status=None,
                                           reason="too_few_valid_replicates")
    _rebh(record, "F3")
    f3 = record["multiplicity"]["F3"]
    assert only_pending_scope(record)
    # F3-MIMIC m = 2 with the NE member at p = 1: 0.02 * 2 / 1 = 0.04, never the m = 1 value 0.02; 0.02 <= 0.025
    assert f3["adjusted"][blocked[0]] == pytest.approx(0.04) and f3["rejected"][blocked[0]] is True
    assert f3["adjusted"][blocked[1]] is None and f3["rejected"][blocked[1]] is False                  # NE_RULE
    assert f3["adjusted"][available[0]] == pytest.approx(0.02) and f3["adjusted"][available[1]] == pytest.approx(0.03)
    f3["adjusted"][blocked[0]] = 0.02                                   # the NE member dropped from F3-MIMIC's m
    assert f"adjusted p-value of {blocked[0]} must be 0.04" in problems(record)


def test_f3_sub_families_partition_its_prespecified_partitions():
    subs = rr.SUBFAMILIES["F3"]
    parts = [part for group in subs.values() for part in group]
    assert set(rr.SUBFAMILIES) == {"F3"} and set(subs) == {"F3-RSNA", "F3-MIMIC"}
    assert len(parts) == len(set(parts)) and set(parts) == set(rr.DERIVED_PARTITIONS["F3"])     # disjoint, exhaustive
    assert subs["F3-RSNA"] == ("external_rsna",) and set(rr.BLOCKED_SCOPE["F3"]) <= set(subs["F3-MIMIC"])


@pytest.mark.parametrize("fam", ["F6", "F7", "F8"])
def test_a_family_without_sub_families_is_adjusted_as_one(record, fam):
    members = record["multiplicity"][fam]["members"]
    assert rr.bh_family(record, fam, members) == rr.bh_publication(record, members)


@pytest.mark.parametrize("edit", ["test_partition", "missing_estimate", "unhashable_partition"])
def test_a_member_outside_both_f3_sub_families_is_refused_never_adjusted(record, edit):
    available, _blocked = blocked_mimic_f3(record)
    members = record["multiplicity"]["F3"]["members"]
    if edit == "test_partition":
        record["estimates"][available[0]]["partition"] = "test"
    elif edit == "missing_estimate":
        record["estimates"].pop(available[0])
    else:
        record["estimates"][available[0]]["partition"] = ["external_rsna"]
    with pytest.raises(rr.RecordError, match="lies in none of them, so it has no family to be adjusted in"):
        rr.bh_family(record, "F3", members)
    if edit == "unhashable_partition":
        return
    out = problems(record)                                              # a controlled validator refusal, no crash
    assert f"multiplicity/F3: F3 is adjusted only within its sub-families F3-RSNA, F3-MIMIC (SPEC §13.3), and " \
           f"{available[0]} (partition " in out
    assert not any(f"adjusted p-value of {eid}" in out or f"the decision on {eid}" in out for eid in members)


@pytest.mark.parametrize(("field", "value", "message"), [
    ("rejected", False, "has no rejection decision: null, never False"),   # an NE convention presenting it as negative
    ("rejected", True, "has no rejection decision: null, never True"),
    ("adjusted", 1.0, "must be None (every member counts in m)"),          # the placeholder published as a q-value
])
def test_a_blocked_member_never_carries_a_q_value_or_a_decision(record, field, value, message):
    _, blocked = blocked_mimic_f3(record)
    record["multiplicity"]["F3"][field][blocked[0]] = value
    assert message in problems(record)


@pytest.mark.parametrize(("edit", "message"), [
    ({"value": 0.1}, "status BLOCKED_DATA_ACCESS must have a null value"),
    ({"ci": {"lower": 0.0, "upper": 0.2, "level": 0.95, "method": "patient_cluster_percentile", "n_valid": 2000,
             "replicates": 2000}}, "carries no interval, p-value or p-value status"),
    ({"ci": {"lower": None, "upper": None, "level": 0.95, "method": "patient_cluster_percentile", "n_valid": 0,
             "replicates": 2000}}, "carries no interval, p-value or p-value status"),
    ({"p_value": 1.0, "p_value_status": "PROPOSED"}, "p_value must be in [0, 1] and only on an OK estimate"),
    ({"p_value_status": "PROPOSED"}, "carries no interval, p-value or p-value status"),
])
def test_a_blocked_estimate_carries_no_effect_interval_or_p_value(record, edit, message):
    _, blocked = blocked_mimic_f3(record)
    record["estimates"][blocked[0]].update(edit)
    assert message in problems(record)


def test_a_blocked_member_cannot_disappear_alone_or_with_its_estimate(record):
    _, blocked = blocked_mimic_f3(record)
    gone = copy.deepcopy(record)                                         # the member alone, BH recomputed
    gone["multiplicity"]["F3"]["members"].remove(blocked[0])
    _rebh(gone, "F3")
    assert f"members must be exactly the required 4 (missing ['{blocked[0]}']" in problems(gone)
    gone = copy.deepcopy(record)                                         # the estimate alone
    gone["estimates"].pop(blocked[0])
    assert f"estimate '{blocked[0]}' not in estimates" in problems(gone)
    gone["multiplicity"]["F3"]["members"].remove(blocked[0])             # member and estimate together
    _rebh(gone, "F3")
    out = problems(gone)
    assert f"components/mimic: estimate '{blocked[0]}' not in estimates" in out
    assert f"multiplicity/F3: {rr.PENDING_EXPECTED_SCOPE}" in out
    gone["components"]["mimic"]["estimates"].remove(blocked[0])          # and from the blocked component too: the
    assert only_pending_scope(gone)                                      # scope hold still refuses the record


def test_a_blocked_member_relabelled_ne_or_placed_outside_mimic_f3_is_refused(record):
    available, blocked = blocked_mimic_f3(record)
    relabelled = copy.deepcopy(record)                                   # NE would publish rejected = false
    relabelled["estimates"][blocked[0]].update(status="NE", reason="too_few_valid_replicates")
    _rebh(relabelled, "F3")
    assert relabelled["multiplicity"]["F3"]["rejected"][blocked[0]] is False
    assert f"estimates/{blocked[0]}: MIMIC is BLOCKED_DATA_ACCESS, so its estimate must be BLOCKED_DATA_ACCESS, " \
           "never 'NE'" in problems(relabelled)
    rsna = copy.deepcopy(record)                                         # RSNA is not covered by the decision
    rsna["estimates"][available[0]].update(status=rr.BLOCKED, value=None, ci=None, p_value=None, p_value_status=None,
                                           reason="synthetic")
    _rebh(rsna, "F3")
    assert f"the BLOCKED_DATA_ACCESS member {available[0]} is not a planned MIMIC comparison of F3" in problems(rsna)
    eid = "interaction_rho.factorial.s17.all.test"                       # nor any member of another family
    record["estimates"][eid].update(status=rr.BLOCKED, value=None, ci=None, p_value=None, p_value_status=None,
                                    reason="synthetic")
    _rebh(record, "F6")
    assert record["multiplicity"]["F6"]["rejected"][eid] is None
    assert f"multiplicity/F6: the BLOCKED_DATA_ACCESS member {eid} is not a planned MIMIC comparison" in problems(record)


@pytest.mark.parametrize("status", [s for s in rr.STATUSES if s not in ("OK", "NE")])
def test_an_accepted_s18_refuses_a_blocked_mimic_placeholder(record, status):
    """Under ``components.mimic`` OK every ``external_mimic`` estimate is OK or NE: BLOCKED_DATA_ACCESS, BLOCKED_COMPUTE,
    DEFERRED and NOT_APPLICABLE are each refused, and an NE with its own reason validates."""

    eid = "rho.cnxt_grid.s17.all.external_mimic"
    record["components"]["mimic"] = {"status": "OK", "estimates": [eid]}   # S18 accepted (SPEC §4.6 L570)
    record["estimates"][eid].update(status=status, reason="synthetic: refused under an accepted S18")
    message = (f"estimates/{eid}: MIMIC is OK after an accepted S18, so each MIMIC estimate is OK or NE with its own "
               f"reason, never {status!r} (no BLOCKED_DATA_ACCESS placeholder)")
    assert message in problems(record)
    record["estimates"][eid].update(status="NE", reason="too_few_valid_replicates")
    rr.validate(record, allow_synthetic=True)                              # nothing else remains


@pytest.mark.parametrize("reason", [
    "BLOCKED_DATA_ACCESS",
    "MIMIC moved to the follow-up paper (D55)",                            # synthetic_record's estimate reason
    "moved to the follow-up paper (D55)",                                  # synthetic_record's component reason
    "S18 is not run and every MIMIC output is BLOCKED_DATA_ACCESS/NE (SPEC §4.6)",   # a D46 refusal of stageio.mimic
    "MIMIC moved to the follow-up paper (D55).",                           # D55 variants: punctuation, wording, case
    "moved to the follow-up paper (SPEC D55)",
    "Moved to the Follow-up Paper, d55",
    "blocked data access",
    "blocked-data-access (D55)",                                           # Gemini review of a332837, finding 1
    "BlockedDataAccess",
    "moved to follow-up paper under decision 55",
    "MIMIC moved to the follow-up paper (D-55)",
    "follow-up paper; ADR-0004 D 55",
    "D46_ACCESS_AFTER_CUTOFF",                                             # the typed D46 labels (S18 Q8, PROPOSED)
    "D46_S18_NOT_FINISHED_BEFORE_S19",
    "d46-access-after-cutoff: archived on 2026-11-07",
    "MIMIC moves to a follow-up paper (D46)",                              # D46 cited (a332837 correction review, M1)
    "moved to a follow-up paper under D46",
    "S18 not finished before S19 (D46)",
    "D46: access after the cut-off",
    "follow-up paper; decision 46",
    "data access blocked",                                                 # the words in the other order
])
def test_an_accepted_s18_refuses_an_ne_mimic_estimate_with_a_blocked_reason(record, reason):
    eid = "rho.cnxt_grid.s17.all.external_mimic"
    record["components"]["mimic"] = {"status": "OK", "estimates": [eid]}
    record["estimates"][eid].update(status="NE", reason=reason)
    assert rr.is_blocked_reason(reason)
    assert problems(record) == (f"1 problem(s): estimates/{eid}: MIMIC is OK after an accepted S18, so an NE MIMIC "
                                f"estimate has its own reason, never the blocked reason {reason!r}")
    record["estimates"][eid].update(reason="empty_denominator")
    rr.validate(record, allow_synthetic=True)


def test_the_blocked_reason_texts_are_the_ones_the_synthetic_record_uses(record):
    eid = "rho.cnxt_grid.s17.all.external_mimic"
    assert rr.is_blocked_reason(record["components"]["mimic"]["reason"])
    assert rr.is_blocked_reason(record["estimates"][eid]["reason"])
    assert all(rr.is_blocked_reason(text) for text in rr.BLOCKED_REASON_TEXTS)
    assert not any(rr.is_blocked_reason(r) for r in ("too_few_valid_replicates", "s18_step_not_built", None, 0))


def test_the_d46_labels_keep_access_and_applicability_apart():
    """a332837 secondary review, S18: the two D46 conditions are typed (access, applicability) and each is a blocked
    reason, never an estimability NE."""

    assert rr.D46_REASONS == {"D46_ACCESS_AFTER_CUTOFF": "access", "D46_S18_NOT_FINISHED_BEFORE_S19": "applicability"}
    assert all(rr.is_blocked_reason(label) for label in rr.D46_REASONS)
    assert rr.is_blocked_reason("D46")                           # D46 decides only MIMIC's inclusion: MIMIC is out


@pytest.mark.parametrize("reason", [
    "s18_step_not_built",
    "verify_on_mount blocked the feature",                                 # lowercase "blocked" alone is legitimate
    "a §4.4 join failure blocked this stratum",
    "estimand 9 (D55) has an empty denominator",                           # D55 without the follow-up paper
    "estimand 9 (decision 55) has an empty denominator",
    "the follow-up paper reports nothing here",                            # the follow-up paper without D55
    "the follow-up paper (D550) is another decision",                      # D55 matched as a whole number only
    "the D460 rule has an empty denominator",                              # D46 matched as a whole number only
])
def test_a_legitimate_ne_reason_is_not_a_blocked_reason(record, reason):
    eid = "rho.cnxt_grid.s17.all.external_mimic"
    assert not rr.is_blocked_reason(reason)
    record["components"]["mimic"] = {"status": "OK", "estimates": [eid]}
    record["estimates"][eid].update(status="NE", reason=reason)
    rr.validate(record, allow_synthetic=True)


def test_an_ne_member_beside_blocked_members_keeps_the_typed_ne_rule(record):
    available, blocked = blocked_mimic_f3(record)
    record["estimates"][available[1]].update(status="NE", value=None, ci=None, p_value=None, p_value_status=None,
                                             reason="too_few_valid_replicates")
    _rebh(record, "F3")
    f3 = record["multiplicity"]["F3"]
    assert only_pending_scope(record)
    assert f3["adjusted"][available[1]] is None and f3["rejected"][available[1]] is False      # NE_RULE, unchanged
    assert all(f3["rejected"][eid] is None for eid in blocked)
    assert f3["adjusted"][available[0]] == pytest.approx(0.02)          # F3-RSNA m stays 2: 0.01 * 2 / 1


def test_s20_prints_a_blocked_members_q_value_and_decision_as_its_status(record):
    available, blocked = blocked_mimic_f3(record)
    record["estimates"][available[1]].update(status="NE", value=None, ci=None, p_value=None, p_value_status=None,
                                             reason="too_few_valid_replicates")
    _rebh(record, "F3")
    for field in ("adjusted", "rejected"):
        assert rr.display(record, rr.pointer("multiplicity", "F3", field, blocked[0])) == rr.BLOCKED
    assert rr.display(record, rr.pointer("multiplicity", "F3", "adjusted", available[1])) == "NE"
    assert rr.display(record, rr.pointer("multiplicity", "F3", "rejected", available[1])) == "no"
    assert rr.display(record, rr.pointer("multiplicity", "F3", "rejected", available[0])) == "yes"
    assert rr.display_p(record, blocked[0]) == rr.BLOCKED
    assert rr.display(record, rr.pointer("estimates", blocked[0], "value")) == rr.BLOCKED


# --- the descriptive presence reference (PI FINAL 1426, option A; contract clauses 3 and 5) -----------------------

PRESENCE = "presence_reference.rho.cnxt_grid.s17.all.test"


def test_presence_reference_estimates_are_descriptive_and_bound_to_their_rho(record):
    rr.validate(record, allow_synthetic=True)
    ids = [e for e, est in record["estimates"].items() if est["estimand"] in rr.PRESENCE_ESTIMANDS]
    assert len(ids) == 4 * 4 + 12 and all(record["estimates"][e]["exposure"] == "descriptive" for e in ids)
    bad = copy.deepcopy(record)
    bad["estimates"][PRESENCE]["reference_for"] = "rho.cnxt_gap.s17.all.test"
    assert "is not the declared {'cell': 'cnxt_grid'}" in problems(bad)
    bad = copy.deepcopy(record)
    del bad["estimates"][PRESENCE]["reference_for"]
    assert "(reference_for): estimate None not in estimates" in problems(bad)
    bad = copy.deepcopy(record)
    bad["estimates"][PRESENCE]["exposure"] = "key_secondary"
    assert "a presence-reference estimate is descriptive" in problems(bad)


def test_presence_reference_values_keep_their_domains(record):
    bad = copy.deepcopy(record)
    bad["estimates"][PRESENCE].update(value=1.2)
    assert "outside the domain" in problems(bad)
    bad = copy.deepcopy(record)
    bad["estimates"]["presence_reference.mae_reference.cnxt_grid.s17.all.test.box_union_fraction"]["ci"]["lower"] = -0.1
    assert "leaves the domain" in problems(bad)
    ne = copy.deepcopy(record)
    ne["estimates"][PRESENCE].update(status="NE", value=None, ci=None,
                                     reason="accompanying_rho_target_set_unusable:box_centroid_x")
    rr.validate(ne, allow_synthetic=True)


def test_a_presence_reference_estimate_never_enters_a_family_or_a_test(record):
    bad = copy.deepcopy(record)
    bad["estimates"][PRESENCE].update(family="F6", p_value=0.01, p_value_status="PROPOSED")
    text = problems(bad)
    assert "a presence-reference estimate is descriptive" in text and "declares family F6 but is not" in text
    bad = copy.deepcopy(record)
    bad["multiplicity"]["F6"]["members"].append(PRESENCE)          # refused, never a crash inside BH
    assert f"the descriptive estimate(s) ['{PRESENCE}'] never enter a Benjamini-Hochberg family" in problems(bad)
    bad = copy.deepcopy(record)
    bad["tests"]["H1"]["estimate"] = PRESENCE
    assert f"tests/H1: the descriptive estimate '{PRESENCE}' is never tested" in problems(bad)


# --- C23 P7: structured predicates (root 0750 B-F) and the plain §11.8 diagnostic of every S16-certified book ---------

def _ante(record, rule=0, feature="box_union_fraction"):
    ants = record["rulebooks"][BOOK]["rules"][rule]["semantic_support"][feature]["antecedents"]
    return ants[next(iter(ants))]


def test_rules_carry_canonical_predicates_their_joined_form_and_a_plain_diagnostic(record):
    from cxr_audit.semtra.production_rules import Predicate, check_semantic_support

    book = record["rulebooks"][BOOK]
    for rule in book["rules"]:
        names = [p["name"] for p in rule["predicates"]]
        assert [Predicate.from_dict(p).to_dict() for p in rule["predicates"]] == rule["predicates"]
        assert names == sorted(names) and rule["boolean_form"] == (" & ".join(names) or "TRUE")
        check_semantic_support(rule["semantic_support"], predicates=rule["predicates"],
                               matched=rule["validation"]["matched"], context=rr.support_context(book, rule),
                               serializer="plain")
    assert [rr.support_context(book, r) for r in book["rules"]] == ["rule", "rule", "default"]
    assert book["rules"][-1]["semantic_support"] == {} and book["rules"][-1]["predicates"] == []
    assert book["rules"][0]["boolean_form"] == "box_band_bottom_fraction <= 0 & box_union_fraction <= 0.12"
    assert book["counts"]["n_conditions_max"] == 2                 # the legacy count derivation is unchanged


@pytest.mark.parametrize(("edit", "message"), [
    (lambda r: r["rules"][0].pop("predicates"), "needs its structured predicates"),
    (lambda r: r["rules"][0]["predicates"][0].update(op=">="), "a predicate is malformed"),
    (lambda r: r["rules"][0]["predicates"][0].update(name="renamed"), "not canonical, unique and in the rule's name"),
    (lambda r: r["rules"][0]["predicates"].reverse(), "not canonical, unique and in the rule's name"),
    (lambda r: r["rules"][0].update(boolean_form="box_union_fraction <= 0.12 & box_band_bottom_fraction <= 0"),
     "is not its predicates' names joined"),                          # never parsed back from the prose order
    (lambda r: r["rules"][-1].update(predicates=r["rules"][1]["predicates"]),
     "only the default rule has no predicates"),
    (lambda r: r["rules"][0].pop("semantic_support"), "semantic_support: semantic_support: missing or not an object"),
    (lambda r: r["rules"][-1].pop("semantic_support"), "semantic_support: semantic_support: missing or not an object"),
    (lambda r: r["rules"][1]["semantic_support"]["box_union_fraction"].update(n_observed_reference=23),
     "counts are not conserved"),
    (lambda r: r["rules"][0]["semantic_support"]["box_union_fraction"].update(dtype="float32"),
     "reference kind, record kind, dtype and unit are inconsistent"),
])
def test_a_changed_predicate_list_or_diagnostic_is_refused(record, edit, message):
    edit(record["rulebooks"][BOOK])
    assert message in problems(record)


def test_the_diagnostic_is_recomputed_from_its_counts_under_the_plain_serializer(record):
    from cxr_audit.semtra.production_rules import support_flags

    a = _ante(record)
    n, k = a["n_comparable"], a["k_agree"]
    assert a["agreement"] == round(k / n, 6) and a["flag_agreement_below_0_70"] is support_flags(k / n, None)[0]
    for change in ({"agreement": k / n}, {"flag_agreement_below_0_70": not a["flag_agreement_below_0_70"]},
                   {"k_agree": k - 1}, {"n_comparable": True}, {"wilson_lb": a["wilson_lb"] + 0.000001}):
        bad = copy.deepcopy(record)
        _ante(bad).update(change)
        assert "semantic_support" in problems(bad), change           # raw copy, forged flag, count, bool, bound
    rr.validate(record, allow_synthetic=True)


def test_applicability_follows_the_book_contract_never_the_presence_of_evidence(record):
    stability = copy.deepcopy(record)
    book = stability["rulebooks"].pop(BOOK)
    book.update(role="stability", head="Y_pcgr_core", seed=23)
    stability["rulebooks"]["cnxt_grid.Y_pcgr_core.s23.d_model"] = book
    assert "present outside the diagnostic's scope" in problems(stability)
    for rule in book["rules"]:
        rule.pop("semantic_support")
    assert "semantic_support" not in problems(stability)               # out of scope: none is required


def test_an_oracle_book_carries_not_applicable_entries_and_its_kind_must_match_its_role(record):
    from cxr_audit.semtra.production_rules import ANTECEDENTS_ARE_THE_REFERENCE

    oracle = copy.deepcopy(record["rulebooks"][BOOK])
    oracle.update(kind="oracle_d_model", role="oracle")
    for rule in oracle["rules"][:-1]:
        rule["semantic_support"] = {
            f: {"status": "NOT_APPLICABLE", "reason": ANTECEDENTS_ARE_THE_REFERENCE,
                "n_decided": rule["validation"]["matched"], "n_observed_reference": e["n_observed_reference"]}
            for f, e in rule["semantic_support"].items()}
    assert rr.support_context(oracle, oracle["rules"][0]) == "oracle"
    good = copy.deepcopy(record)
    good["rulebooks"]["cnxt_grid.Y_pcgr_core.s17.oracle_d_model"] = oracle
    rr.validate(good, allow_synthetic=True)
    bad = copy.deepcopy(good)
    bad["rulebooks"]["cnxt_grid.Y_pcgr_core.s17.oracle_d_model"]["rules"][0]["semantic_support"] = copy.deepcopy(
        record["rulebooks"][BOOK]["rules"][0]["semantic_support"])
    assert "oracle keys" in problems(bad)                              # an ordinary entry in an oracle book
    bad = copy.deepcopy(good)
    bad["rulebooks"]["cnxt_grid.Y_pcgr_core.s17.oracle_d_model"]["role"] = "companion_label"
    assert "role 'companion_label' and kind 'oracle_d_model' disagree" in problems(bad)
    bad = copy.deepcopy(record)
    bad["rulebooks"][BOOK]["role"] = "oracle"
    assert "role 'oracle' and kind 'd_model' disagree" in problems(bad)
