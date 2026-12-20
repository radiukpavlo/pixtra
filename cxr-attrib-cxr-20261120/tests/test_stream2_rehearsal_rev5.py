"""REV5 as accepted AS MODIFIED (R-a, R-b of the 1928 ruling): the USD5 run ceiling beside 300 seconds and the US$2.50
cap per fit, and the versioned, synthetic-only PI M-4 assumed-terms basis.

Generated terms only: every term value is a labelled test fixture. The M-4 records carry the real pinned PI FINAL
path, SHA-256 and M-4 text, because the reader accepts no other source; they are still not a launch profile."""
from __future__ import annotations

import dataclasses
import json
from decimal import Decimal
from types import SimpleNamespace

import pytest
import stream2_rehearsal_fixtures as fx
from stream2_rehearsal_fixtures import (
    WEIGHTS,
    Clockwork,
    checked_inputs,
    read_terms,
    terms_doc,
    terms_raw,
)

from cxr_audit.cloud import rehearsal_authority as authority
from cxr_audit.cloud import rehearsal_inventory as inventory
from cxr_audit.cloud import rehearsal_plan as plan
from cxr_audit.cloud import rehearsal_terms as terms

REHEARSAL = terms.REHEARSAL_PURPOSE
# The values listed in REV5 D-3, kept only as the negative control the 1928 ruling requires.
REV5_LISTED = {"lambda_s": "120", "sigma_s": "30", "p_s": "30", "l_s": "60", "n_w": 3, "window_kind": "absolute",
               "window_s": None, "o_ser_bytes": 65536, "egress_usd_per_gib": "0.04", "retention_usd": "0",
               "other_fees_usd": "0", "cost_rounding_usd": "0.01"}


def _refusal(reason: str):
    return pytest.raises(terms.RehearsalRefusal, match=f"^{reason}:")


def _m4_context(**overrides):
    """A checked M-4 context: its t0 lies after the generated M-4 record, which lies after the PI FINAL."""
    return fx.fit_context(checked_inputs(Clockwork()), t0=fx.M4_T0, _kind="m4",
                          evidence_overrides={"rate": {"observed_date": fx.M4_T0[:10]}}, **overrides)


def _read(doc: dict, purpose=REHEARSAL) -> terms.Terms:
    raw = terms.canonical_bytes(doc, newline=True)
    return terms.read_terms(raw, terms.sha256_hex(raw), purpose=purpose)


# ---- R-b: the two schemas and the three bases ----

def test_the_m4_basis_reads_as_assumed_terms_bound_to_its_authority():
    t = read_terms(_kind="m4")
    assert (t.schema, t.basis, t.purpose) == (terms.TERMS_SCHEMA_V2, terms.BASIS_M4, REHEARSAL)
    assert t.provider_terms == terms.ASSUMED_UNDER_M4 and t.limitations == (fx.M4_LIMITATION,)
    assert t.basis_record() == {"terms_sha256": terms.sha256_hex(terms_raw(_kind="m4")),
                                "terms_schema": terms.TERMS_SCHEMA_V2, "terms_basis": terms.BASIS_M4,
                                "terms_purpose": REHEARSAL, "provider_terms": "ASSUMED_UNDER_M4",
                                "assumption_authority_sha256": terms.PI_M4_AUTHORITY_SHA256}
    assert terms.PI_M4_VERBATIM.startswith("Accept residual provider risk for this synthetic rehearsal only:")


@pytest.mark.parametrize("kind", ["v1", "written2"])
def test_a_written_provider_record_stays_blocked(kind):
    t = read_terms(_kind=kind)
    assert t.basis == terms.BASIS_WRITTEN and t.provider_terms == terms.BLOCKED_PROVIDER_TERMS
    assert t.schema == (terms.TERMS_SCHEMA if kind == "v1" else terms.TERMS_SCHEMA_V2)
    assert t.basis_record()["assumption_authority_sha256"] is None and t.limitations == ()


def test_the_legacy_schema_is_never_reinterpreted():
    for extra in ({"basis": terms.BASIS_M4}, {"purpose": REHEARSAL}, {"basis": terms.BASIS_WRITTEN}):
        with _refusal("terms_invalid"):
            _read({**terms_doc(), **extra})
    with _refusal("terms_invalid"):
        _read({**terms_doc(), "schema": "cxr_audit.modal_provider_terms/3"})


@pytest.mark.parametrize(("kind", "change", "reason"), [
    ("m4", {"basis": "modal_assumed"}, "terms_basis_invalid"),
    ("m4", {"basis": None}, "terms_basis_invalid"),
    ("written2", {"labels": {}}, "terms_invalid"),                    # labels belong to the M-4 basis only
    ("m4", {"labels": None}, "terms_invalid"),
    ("m4", {"limitations": []}, "terms_invalid"),
    ("m4", {"limitations": ["same", "same"]}, "terms_invalid"),
    ("m4", {"limitations": [" padded"]}, "terms_invalid"),
    ("m4", {"limitations": ["x" * (terms.LIMITATION_MAX + 1)]}, "terms_invalid"),
    ("m4", {"recorded_utc": "2026-10-24 11:00:00"}, "term_invalid"),
])
def test_a_malformed_v2_record_refuses(kind, change, reason):
    with _refusal(reason):
        _read({**terms_doc(_kind=kind), **change})


def test_every_m4_term_is_labelled_assumed():
    doc = terms_doc(_kind="m4")
    with _refusal("terms_invalid"):
        _read({**doc, "labels": {**doc["labels"], "n_w": "OBSERVED"}})
    labels = dict(doc["labels"])
    del labels["p_s"]
    with _refusal("terms_invalid"):
        _read({**doc, "labels": labels})


@pytest.mark.parametrize("source", [
    {**terms.M4_SOURCE, "question": "Q-M1", "received_utc": "2026-10-25T17:00:00Z"},   # a fabricated provider receipt
    {**terms.M4_SOURCE, "authority_sha256": "0" * 64},
    {**terms.M4_SOURCE, "authority_path": "requests/other_FINAL.md"},
    {**terms.M4_SOURCE, "verbatim": terms.PI_M4_VERBATIM + " "},
    {"question": "Q-M1", "verbatim": fx.VERBATIM, "received_utc": "2026-10-24T10:00:00Z"},
])
def test_the_m4_basis_has_exactly_its_pinned_pi_source(source):
    with _refusal("terms_invalid"):
        _read({**terms_doc(_kind="m4"), "sources": [source]})
    with _refusal("terms_invalid"):
        _read({**terms_doc(_kind="m4"), "sources": [dict(terms.M4_SOURCE), source]})


def test_assumed_inputs_still_never_default():
    for overrides, reason in (({"inventory_complete": None}, "inventory_unproved"),
                              ({"timeouts_enforced_per_attempt": False}, "timeouts_unproved"),
                              ({"lambda_s": None, "h_max_s": None}, None),
                              ({"window_kind": None}, "window_kind_unstated"),
                              ({"p_s": "1e1"}, "term_invalid")):
        if reason is None:
            with _refusal("horizon_not_finite"):
                terms.horizon_seconds(read_terms(_kind="m4", **overrides))
        else:
            with _refusal(reason):
                read_terms(_kind="m4", **overrides)
    doc = terms_doc(_kind="m4")
    del doc["terms"]["listing_settle_s"]
    with _refusal("terms_invalid"):
        _read(doc)


# ---- R-b: purpose, at the reader and downstream ----

@pytest.mark.parametrize("purpose", [None, "", "rehearsal", "W5", 1, REHEARSAL.upper()])
def test_an_omitted_or_unknown_purpose_refuses(purpose):
    for kind in ("v1", "written2", "m4"):
        with _refusal("purpose_invalid"):
            _read(terms_doc(_kind=kind), purpose=purpose)


@pytest.mark.parametrize("purpose", terms.STUDY_PURPOSES)
def test_the_m4_basis_refuses_every_study_purpose(purpose):
    with _refusal("terms_basis_not_for_study_waves"):
        _read(terms_doc(_kind="m4"), purpose=purpose)                  # read for a study wave
    with _refusal("terms_basis_not_for_study_waves"):
        _read({**terms_doc(_kind="m4"), "purpose": purpose})            # written for one
    with _refusal("terms_basis_not_for_study_waves"):
        terms.require_terms(read_terms(_kind="m4"), purpose)           # parsed for the rehearsal, passed on later


def test_a_written_record_keeps_its_own_purpose():
    assert _read({**terms_doc(_kind="written2"), "purpose": "W1"}, purpose="W1").purpose == "W1"
    with _refusal("terms_purpose_mismatch"):
        _read(terms_doc(_kind="written2"), purpose="W1")
    with _refusal("terms_purpose_mismatch"):
        terms.require_terms(read_terms(), "W4")
    with _refusal("terms_purpose_mismatch"):
        terms.lifecycle(_read({**terms_doc(_kind="written2"), "purpose": "S06"}, purpose="S06"), weights_length=100)


def test_only_the_reader_makes_checked_terms():
    t = read_terms(_kind="m4")
    assert terms.require_terms(t, REHEARSAL) is t
    namespace = SimpleNamespace(**{f.name: getattr(t, f.name) for f in dataclasses.fields(t)})
    for copy in (dataclasses.replace(t, basis=terms.BASIS_WRITTEN), dataclasses.replace(t, purpose="W1"),
                 dataclasses.replace(t), namespace):
        with _refusal("terms_unchecked"):
            terms.require_terms(copy, REHEARSAL)
        with _refusal("terms_unchecked"):
            terms.lifecycle(copy, weights_length=100)
    with pytest.raises((TypeError, ValueError)):                       # ValueError before Python 3.13
        dataclasses.replace(t, checked=object())                       # the marker is not a copyable field


# ---- R-a: 300 seconds kept, US$2.50 added, US$5.00 total ----

def test_the_listed_rev5_profile_refuses_the_seconds_ceiling():
    t = read_terms(_kind="m4", **REV5_LISTED)
    assert terms.horizon_seconds(t) == 105 + 300 + 120 + 30 + 60 == 615
    assert terms.per_attempt_seconds(t) == Decimal(180) and terms.total_starts(t, 615) == 3
    with _refusal("seconds_ceiling"):                                  # X_f = 540 > 300; no US$ cap waives it
        terms.lifecycle(t, weights_length=100)
    with _refusal("seconds_ceiling"):
        terms.fit_envelope("convnext_tiny", t, Decimal("0.0001"), weights_length=100)
    cap = terms.frame_cap(t, 3)
    assert cap == (256 << 20) // 3 - 65536 - 4096 - 65536 == 89_343_317
    assert cap - terms.FRAME_PREFIX - terms.HEADER_MAX == 89_277_765    # the largest admissible weight length


def test_two_starts_need_p_plus_l_at_most_60_seconds():
    at_bound = read_terms(_kind="m4", **{**REV5_LISTED, "n_w": 2, "p_s": "30", "l_s": "30"})
    life = terms.lifecycle(at_bound, weights_length=100)
    assert (life.n_total, life.x_f_s) == (2, 300)
    assert terms.frame_cap(at_bound, 2) == (256 << 20) // 2 - 65536 - 4096 - 65536 == 134_082_560
    with _refusal("seconds_ceiling"):
        terms.lifecycle(read_terms(_kind="m4", **{**REV5_LISTED, "n_w": 2, "p_s": "30", "l_s": "31"}),
                        weights_length=100)
    with _refusal("frame_cap_too_small"):                              # the exact weights still decide admission
        terms.lifecycle(at_bound, weights_length=134_082_560 - terms.FRAME_PREFIX - terms.HEADER_MAX + 1)


def test_the_fit_cap_refuses_an_envelope_above_2_50_before_any_total():
    t = read_terms(_kind="m4")                                         # X_f = 210 s
    assert terms.fit_envelope("convnext_tiny", t, Decimal("0.0117"), weights_length=100).total_usd <= Decimal("2.50")
    with _refusal("fit_usd_cap"):
        terms.fit_envelope("convnext_tiny", t, Decimal("0.0120"), weights_length=100)
    envelope = terms.fit_envelope("convnext_tiny", t, Decimal("0.0006"), weights_length=100)
    over = dataclasses.replace(envelope, total_usd=Decimal("2.500001"))
    with _refusal("fit_usd_cap"):
        terms.ceiling_check(closed_actual_usd=[], unclosed_envelope_usd=[], new_envelope=over, total_bytes=[])
    assert terms.ceiling_check(closed_actual_usd=[Decimal("2.50")], unclosed_envelope_usd=[Decimal("2.348")],
                               new_envelope=envelope, total_bytes=[]) == Decimal("5.000000")


def test_an_actual_charge_above_its_admitted_envelope_breaches_below_every_cap():
    """1928 R-a: admitted 0.35, actual 0.40, per-fit cap 2.50, run below 5.00: only F-A catches it, and it is
    terminal."""
    ctx = _m4_context()
    admitted = dataclasses.replace(ctx.envelope, compute_usd=Decimal("0.35"), total_usd=Decimal("0.35"))
    assert admitted.total_usd < Decimal("0.40") < terms.FIT_USD_CAP
    work = SimpleNamespace(ctx=SimpleNamespace(envelope=admitted, terms=ctx.terms))
    seconds = str(admitted.lifecycle.x_f_s)
    terms.after_fit_check(billed_seconds=Decimal(seconds), actual_total_usd=Decimal("0.40"))   # the caps pass
    authority._Authorizer.within_envelope(work, {"billed_items_usd": {"compute": "0.35"}, "billed_seconds": seconds,
                                                 "actual_total_usd": "0.35"})
    with _refusal("envelope_breach"):
        authority._Authorizer.within_envelope(work, {"billed_items_usd": {"compute": "0.40"},
                                                     "billed_seconds": seconds, "actual_total_usd": "0.40"})


def test_billed_seconds_over_300_breach_even_within_money():
    record = {"run_id": fx.RUN, "fit": fx.FIT, "billed_seconds": "300.000001"}
    with _refusal("envelope_breach"):
        inventory.reconcile_cost(record, {"compute": "0.1890"}, terms_basis=read_terms(_kind="m4").basis_record(),
                                 rate_usd_per_s=Decimal("0.00063"),
                                 rounding_usd=Decimal("0.01"))


# ---- binding into J0, envelopes and the plan ----

def test_j0_binds_the_m4_basis_and_both_money_bounds():
    ctx = _m4_context()
    record = ctx.j0_record()
    assert record["schema"] == authority.J0_SCHEMA == "cxr_audit.rehearsal_submit_intent/2"
    assert (record["constants"]["usd_ceiling"], record["constants"]["fit_usd_cap"]) == ("5.00", "2.50")
    assert record["constants"]["seconds_ceiling"] == 300
    for part in (record["terms"], record["envelope"]):
        assert {key: part[key] for key in ctx.terms.basis_record()} == ctx.terms.basis_record()
        assert part["provider_terms"] == "ASSUMED_UNDER_M4" and part["terms_basis"] == terms.BASIS_M4
    legacy = fx.fit_context(checked_inputs(Clockwork())).j0_record()
    assert legacy["terms"]["provider_terms"] == "BLOCKED_PROVIDER_TERMS" and ctx.j0_bytes() != fx.fit_context(
        checked_inputs(Clockwork())).j0_bytes()


def _plan(**overrides) -> dict:
    raw = terms_raw(**overrides)
    return plan.plan_report(terms_raw=raw, terms_sha256=terms.sha256_hex(raw), cloud_raw=fx.CLOUD_RAW,
                            weights_lengths={fit: len(WEIGHTS) for fit in terms.FITS})


def test_the_plan_says_assumed_under_m4_and_still_never_authorizes():
    report = _plan(_kind="m4")
    assert (report["schema"], report["state"], report["launch_authorized"]) == (plan.PLAN_SCHEMA, "NOT_LAUNCHED", False)
    assert report["provider_terms"] == "ASSUMED_UNDER_M4" and report["terms"]["terms_basis"] == terms.BASIS_M4
    assert report["assumption"] == {"note": terms.M4_NOTE, "limitations": [fx.M4_LIMITATION]}
    assert all(fit["provider_terms"] == "ASSUMED_UNDER_M4" for fit in report["fits"].values())
    assert plan.UNAVAILABLE_PROVIDER_TERMS not in report["unavailable"]
    assert set(report["unavailable"]) == set(plan.UNAVAILABLE) - {plan.UNAVAILABLE_PROVIDER_TERMS}
    assert any("other-vendor APPROVE" in item for item in report["unavailable"])
    assert "usd1_ceiling" not in report and report["usd_ceiling"] == "5.00"
    blocked = _plan()
    assert blocked["provider_terms"] == "BLOCKED_PROVIDER_TERMS" and blocked["unavailable"] == list(plan.UNAVAILABLE)


def test_the_plan_refuses_the_listed_rev5_profile():
    with _refusal("seconds_ceiling"):
        _plan(_kind="m4", **REV5_LISTED)


# ---- D-4: the assumption report ----

def _sha(n: int) -> str:
    return f"{n:064x}"


def test_unobserved_assumptions_stay_not_observable():
    report = terms.assumption_report(read_terms(_kind="m4"), {})
    assert report["schema"] == terms.ASSUMPTION_REPORT_SCHEMA and report["provider_terms"] == "ASSUMED_UNDER_M4"
    assert report["assumption_authority_sha256"] == terms.PI_M4_AUTHORITY_SHA256 and report["terminal"] is None
    assert [row["term"] for row in report["rows"]] == sorted(terms.TERM_FIELDS)
    assert {row["status"] for row in report["rows"]} == {"NOT_OBSERVABLE"}
    row = {r["term"]: r for r in report["rows"]}
    assert row["inventory_complete"]["assumed"] is True and row["p_s"]["assumed"] == "10"
    assert row["h_max_s"]["assumed"] is None and report["note"] == terms.M4_NOTE


@pytest.mark.parametrize(("term", "observed", "status"), [
    ("n_w", 2, "HELD"), ("n_w", 3, "NOT_HELD"),
    ("p_s", "10", "HELD"), ("p_s", "10.000001", "NOT_HELD"),
    ("sigma_s", "31", "NOT_HELD"), ("retention_usd", "0.001", "HELD"), ("other_fees_usd", "0.000001", "NOT_HELD"),
    ("h_max_s", "900", "NOT_ASSUMED"),
    ("inventory_complete", True, "HELD"), ("inventory_complete", False, "NOT_HELD"),
    ("timeouts_enforced_per_attempt", False, "NOT_HELD"), ("listing_complete", True, "HELD"),
    ("termination_causes", ["completed", "timeout"], "HELD"), ("termination_causes", ["evicted"], "NOT_HELD"),
    ("window_kind", "absolute", "HELD"), ("window_kind", "sliding", "NOT_HELD"),
    ("window_s", "60", "NOT_ASSUMED"),
])
def test_an_observation_holds_or_contradicts_its_assumption(term, observed, status):
    report = terms.assumption_report(read_terms(_kind="m4"),
                                     {term: {"observed": observed, "evidence_sha256": _sha(7)}})
    row = next(r for r in report["rows"] if r["term"] == term)
    assert (row["status"], row["evidence_sha256"]) == (status, _sha(7))
    assert report["terminal"] == ("provider_terms_contradicted" if status == "NOT_HELD" else None)
    assert sum(r["status"] != "NOT_OBSERVABLE" for r in report["rows"]) == 1


@pytest.mark.parametrize("observations", [
    {"surprise": {"observed": "1", "evidence_sha256": _sha(1)}},
    {"p_s": {"observed": "1"}},                                        # no evidence
    {"p_s": {"observed": "1", "evidence_sha256": "A" * 64}},
    {"p_s": {"observed": "1", "evidence_sha256": _sha(1), "note": "x"}},
    {"p_s": {"observed": 1.5, "evidence_sha256": _sha(1)}},
    {"n_w": {"observed": "2", "evidence_sha256": _sha(1)}},
    {"inventory_complete": {"observed": "true", "evidence_sha256": _sha(1)}},
    {"termination_causes": {"observed": "completed", "evidence_sha256": _sha(1)}},
    {"window_kind": {"observed": "rolling", "evidence_sha256": _sha(1)}},
    ["p_s"],
])
def test_a_malformed_observation_refuses(observations):
    with _refusal("observation_invalid"):
        terms.assumption_report(read_terms(_kind="m4"), observations)


def test_only_checked_m4_terms_have_an_assumption_report():
    with _refusal("terms_basis_invalid"):
        terms.assumption_report(read_terms(), {})
    with _refusal("terms_unchecked"):
        terms.assumption_report(dataclasses.replace(read_terms(_kind="m4")), {})


# ---- the 1928 review round: timing, crash-free refusals, downstream checks and close-path labels ----

def test_an_m4_record_cannot_predate_its_authority_or_postdate_t0():
    with _refusal("assumption_time_invalid"):
        _read({**terms_doc(_kind="m4"), "recorded_utc": "2026-10-25T16:56:59Z"})
    at_authority = _read({**terms_doc(_kind="m4"), "recorded_utc": terms.PI_M4_AUTHORITY_UTC})
    assert at_authority.recorded_utc == "2026-10-25T16:57:00Z"
    with _refusal("terms_time_invalid"):                               # the default generated t0 is a day earlier
        fx.fit_context(checked_inputs(Clockwork()), _kind="m4")
    assert _m4_context().terms.recorded_utc == fx.M4_RECORDED


@pytest.mark.parametrize("change", [{"limitations": [{}]}, {"limitations": [["x"]]}, {"limitations": [1]}])
def test_an_unhashable_limitation_refuses_rather_than_crashing(change):
    with _refusal("terms_invalid"):
        _read({**terms_doc(_kind="m4"), **change})


@pytest.mark.parametrize("causes", [[{}], [["completed"]], [None]])
def test_an_unhashable_cause_refuses_rather_than_crashing(causes):
    with _refusal("terms_invalid"):
        read_terms(_kind="m4", termination_causes=causes)


def test_the_inventory_needs_the_readers_terms():
    t = read_terms(_kind="m4")
    life = terms.lifecycle(t, weights_length=100)
    kw = {"run_id": fx.RUN, "fit": fx.FIT, "app_id": fx.APP_ID, "function_call_id": fx.CALL_ID, "t0_utc": fx.T0,
          "lifecycle": life}
    assert inventory.expected_for(**kw, terms=t).termination_causes == t.termination_causes
    with _refusal("terms_unchecked"):
        inventory.expected_for(**kw, terms=dataclasses.replace(t, termination_causes=("anything",)))
    with _refusal("terms_basis_not_for_study_waves"):
        terms.require_terms(t, "S06")


def test_the_cost_core_binds_the_exact_terms_basis():
    record = {"run_id": fx.RUN, "fit": fx.FIT, "billed_seconds": "48"}
    basis = read_terms(_kind="m4").basis_record()
    core = inventory.reconcile_cost(record, {"compute": "0.0336"}, terms_basis=basis,
                                    rate_usd_per_s=Decimal("0.0007"), rounding_usd=Decimal("0.01"))
    assert core["schema"] == inventory.COST_SCHEMA == "cxr_audit.rehearsal_cost/2" and core["terms"] == basis
    for bad in ({}, {**basis, "extra": 1}, None):
        with _refusal("money_invalid"):
            inventory.reconcile_cost(record, {"compute": "0.0336"}, terms_basis=bad,
                                     rate_usd_per_s=Decimal("0.0007"), rounding_usd=Decimal("0.01"))


@pytest.mark.parametrize("change", [{"terms_basis": terms.BASIS_M4}, {"terms_purpose": "W1"},
                                    {"provider_terms": "ASSUMED_UNDER_M4"}])
def test_a_j0_whose_terms_basis_changed_is_unvalidated(tmp_path, change):
    """The negative context control: J0 bytes that relabel the basis or purpose are not the checked context's J0."""
    fit = fx.Fit(tmp_path)
    fit.j0()
    doc = json.loads(fit.raw(fx.FILES["J0"]))
    doc["terms"] = {**doc["terms"], **change}
    (fit.journal / fx.FILES["J0"]).write_bytes(terms.canonical_bytes(doc, newline=True))
    result = fit.authorize()
    assert not result.granted("j0") and result.grants["j0"].reason == "j0_unvalidated"
    assert result.terms["provider_terms"] == "BLOCKED_PROVIDER_TERMS"


def _to_cost(fit, **cost):
    fit.live()
    fit.stop()
    fit.account()
    fit.retain()
    return fit.cost(**cost)


def test_end_to_end_an_actual_total_over_its_envelope_breaches_with_each_item_and_the_run_within_bounds(tmp_path):
    """1928 R-a through authorize: every item within its own bound (compute within X_f * r plus rounding), the fit
    below US$2.50 and the run (prior 4.0) below US$5.00, yet the actual total exceeds the admitted envelope."""
    fit = fx.Fit(tmp_path, cost_rounding_usd="0.2")
    assert fit.ctx.envelope.total_usd == Decimal("0.173")
    _to_cost(fit, items={"compute": "0.2"}, prior=("4.0",))
    result = fit.authorize()
    assert result.grants["cost"].reason == "envelope_breach" and not result.granted("closed")
    assert (fit.journal / fx.FILES["J11"]).exists()                    # retained, never rewritten


def test_every_close_path_record_carries_the_terms_basis(tmp_path):
    fit = fx.Fit(tmp_path)
    fit.closed()
    result = fit.authorize()
    assert result.granted("closed") and result.assumption_report is None
    basis = fit.ctx.terms.basis_record()
    assert dict(result.terms) == basis
    assert json.loads(fit.raw(fx.FILES["J11"]))["core"]["terms"] == basis
    assert json.loads(fit.raw(fx.FILES["J12"]))["terms"] == basis


def test_a_j12_with_another_terms_basis_is_unbound(tmp_path):
    fit = fx.Fit(tmp_path)
    fit.closed()
    doc = json.loads(fit.raw(fx.FILES["J12"]))
    doc["terms"] = {**doc["terms"], "provider_terms": "ASSUMED_UNDER_M4"}
    (fit.journal / fx.FILES["J12"]).write_bytes(terms.canonical_bytes(doc, newline=True))
    assert fit.authorize().grants["closed"].reason == "closure_unbound"


def test_the_assumption_report_comes_from_the_validated_records_only():
    ctx = _m4_context()
    shas = {fx.FILES["J9"]: _sha(9), fx.FILES["J11"]: _sha(11)}
    work = SimpleNamespace(ctx=ctx, sha=shas.__getitem__,
                           inventory={"attempts": 2, "entries": [{"termination_cause": "completed"},
                                                                 {"termination_cause": "preempted"}]},
                           cost_core={"billed_items_usd": {"compute": "0.1", "retention": "0.0010"}})
    report = authority._Authorizer._assumption_report(work)
    rows = {row["term"]: row for row in report["rows"]}
    assert report["terminal"] is None and report["provider_terms"] == "ASSUMED_UNDER_M4"
    assert (rows["termination_causes"]["status"], rows["termination_causes"]["evidence_sha256"]) == ("HELD", _sha(9))
    assert (rows["n_w"]["observed"], rows["n_w"]["status"]) == (2, "HELD")
    assert (rows["retention_usd"]["status"], rows["retention_usd"]["evidence_sha256"]) == ("HELD", _sha(11))
    assert rows["other_fees_usd"]["status"] == rows["p_s"]["status"] == "NOT_OBSERVABLE"
    work.inventory = {"attempts": 3, "entries": [{"termination_cause": "evicted"}]}
    report = authority._Authorizer._assumption_report(work)
    assert report["terminal"] == "provider_terms_contradicted"


# ---- CF1 of the 0314 ruling: whole M-4 closures through authorize, on a valid timebase, with nothing patched ----

def _m4_fit(tmp_path, **term_overrides):
    """A generated M-4 fit whose whole timebase starts at M4_T0, after the M-4 record and the PI FINAL."""
    return fx.Fit(tmp_path, t0=fx.M4_T0, _kind="m4", **term_overrides)


def test_the_timebase_moves_every_generated_instant_name_and_clock():
    tb = fx.Timebase(fx.M4_T0)
    assert (tb.t0, tb.at(0), tb.at(-1), tb.at(3600)) == (fx.M4_T0, fx.M4_T0, "2026-10-25T17:59:59Z",
                                                         "2026-10-25T19:00:00Z")
    assert (tb.wave, tb.app_name) == ("REH-20261025T180000Z-convnext_tiny",
                                      "cxr-reh-20261025T180000Z-convnext_tiny-0a1b2c3d")
    default = fx.Timebase()
    assert (default.wave, default.app_name, default.t0_s, default.at(5)) == (
        fx.WAVE, fx.APP_NAME, fx.T0_S, "2026-10-24T12:00:05Z")                # the original fixture values exactly


def test_a_valid_m4_closure_through_authorize_is_closed_under_assumptions(tmp_path):
    fit = _m4_fit(tmp_path)
    assert fit.ctx.t0_utc == fx.M4_T0 and fit.ctx.wave_id == fit.tb.wave and fit.ctx.terms.basis == terms.BASIS_M4
    fit.closed()
    result = fit.authorize()
    assert all(result.granted(name) for name in authority.GRANTS), {k: v.reason for k, v in result.grants.items()}
    assert dict(result.terms) == fit.ctx.terms.basis_record() and result.terms["provider_terms"] == "ASSUMED_UNDER_M4"
    report = result.assumption_report
    rows = {row["term"]: row for row in report["rows"]}
    assert report["terminal"] is None and report["note"] == terms.M4_NOTE
    assert (rows["termination_causes"]["observed"], rows["termination_causes"]["status"],
            rows["termination_causes"]["evidence_sha256"]) == (["completed"], "HELD", fit.sha(fx.FILES["J9"]))
    assert (rows["n_w"]["observed"], rows["n_w"]["status"]) == (1, "HELD")
    assert rows["retention_usd"]["status"] == rows["p_s"]["status"] == "NOT_OBSERVABLE"     # no retention charged
    assert json.loads(fit.raw(fx.FILES["J0"]))["terms"]["provider_terms"] == "ASSUMED_UNDER_M4"
    assert json.loads(fit.raw(fx.FILES["J11"]))["core"]["terms"]["terms_basis"] == terms.BASIS_M4
    assert json.loads(fit.raw(fx.FILES["J12"]))["terms"] == fit.ctx.terms.basis_record()


def test_a_data_contradicted_m4_assumption_is_terminal_through_authorize(tmp_path):
    """The charged retention (US$0.000001, within the envelope's 6-place rounding of the assumption) exceeds the
    assumed US$0.0000005: accounting and cost pass, the assumption report is NOT_HELD and closure is refused."""
    fit = _m4_fit(tmp_path, retention_usd="0.0000005")
    assert fit.ctx.envelope.retention_usd == Decimal("0.000001")
    fit.live()
    fit.stop()
    fit.account()
    fit.retain()
    fit.cost(items={"compute": "0.0336", "retention": "0.000001"})
    fit.close()
    result = fit.authorize()
    assert result.granted("cost") and result.grants["closed"].reason == "provider_terms_contradicted"
    report = result.assumption_report
    row = next(r for r in report["rows"] if r["term"] == "retention_usd")
    assert (row["assumed"], row["observed"], row["status"]) == ("0.0000005", "0.000001", "NOT_HELD")
    assert row["evidence_sha256"] == fit.sha(fx.FILES["J11"])
    assert report["terminal"] == "provider_terms_contradicted"
    assert (fit.journal / fx.FILES["J12"]).exists()                    # every record kept; nothing rewritten


def test_an_m4_fit_on_the_default_timebase_fails_early_and_typed(tmp_path):
    with pytest.raises(terms.RehearsalRefusal, match="^terms_time_invalid:"):
        fx.Fit(tmp_path, _kind="m4")
