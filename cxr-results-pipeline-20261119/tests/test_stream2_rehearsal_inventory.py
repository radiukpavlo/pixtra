"""Rehearsal inventory: each read validated on its own, the two reads compared, markers (I-3) and cost (I-4).

Generated provider-shaped records only: the normalized form stands in for a provider record whose completeness and
format Modal has not stated (Q-M9), so nothing here is provider evidence."""
from __future__ import annotations

import datetime
import json
from decimal import Decimal

import pytest
from stream2_rehearsal_fixtures import APP_ID, CALL_ID, FIT, RUN, T0, marker, read_terms

from cxr_audit.cloud import rehearsal_frame as frame
from cxr_audit.cloud import rehearsal_inventory as inventory
from cxr_audit.cloud import rehearsal_terms as terms


def _mapping(accepts, name="generated_exact_elapsed"):
    """A GENERATED test mapping. It stands in for the Q-M9 mapping that Modal has not stated; it is not a provider
    statement, its evidence digest is of a generated sentence, and it is never used outside tests."""
    return inventory.BillingMapping(name, 1, terms.sha256_hex(b"GENERATED TEST MAPPING, not a provider statement"),
                                    accepts)


EXACT_ELAPSED = _mapping(lambda entry, start, end, billed: billed == Decimal(end - start))


def _expected(*, call=CALL_ID, billing=EXACT_ELAPSED, **term_overrides):
    t = read_terms(**term_overrides)
    return inventory.expected_for(run_id=RUN, fit=FIT, app_id=APP_ID, function_call_id=call, t0_utc=T0,
                                  lifecycle=terms.lifecycle(t, weights_length=100), terms=t, billing=billing)


def _life(**term_overrides):
    return terms.lifecycle(read_terms(**term_overrides), weights_length=100)


def _at(offset: int) -> str:
    """The generated t0 plus ``offset`` seconds, as a strict UTC instant."""
    base = datetime.datetime(2026, 10, 24, 12, 0, 0, tzinfo=datetime.UTC)
    return (base + datetime.timedelta(seconds=offset)).strftime("%Y-%m-%dT%H:%M:%SZ")


def _entry(task="ta-1", **changes):
    doc = {"task_id": task, "app_id": APP_ID, "function": "rehearse_fit", "function_call_id": CALL_ID,
           "input_id": "in-1", "created_utc": "2026-10-24T12:00:01Z", "start_utc": "2026-10-24T12:00:02Z",
           "end_utc": "2026-10-24T12:00:50Z", "termination_cause": "completed", "billed_seconds": "48"}
    doc.update(changes)
    return doc


def _raw(entries, *, app_id=APP_ID, pretty=False):
    return json.dumps({"app_id": app_id, "entries": entries}, indent=2 if pretty else None).encode()


def _line(task="ta-1", nonce="0" * 31 + "1", **kwargs):
    return frame.marker_line(marker(task_id=task, nonce=nonce, **kwargs))


def _record(entries=None, *, second=None, lines=None, delivering="default", expected=None):
    entries = [_entry()] if entries is None else entries
    delivered = marker() if delivering == "default" else delivering
    return inventory.inventory_record([_raw(entries), _raw(entries if second is None else second, pretty=True)],
                                      expected or _expected(), [_line()] if lines is None else lines, delivered)


def _fails(reason="accounting_failed"):
    return pytest.raises(terms.RehearsalRefusal, match=f"^{reason}:")


# ---- the positive census ----

def test_two_equal_reads_reconcile_with_the_delivering_marker():
    record = _record()
    assert record["schema"] == inventory.INVENTORY_SCHEMA and record["app_id"] == APP_ID
    assert record["entries"] == [_entry()] and record["classes"] == {"ta-1": "marked"}
    assert (record["attempts"], record["billed_seconds"], record["delivering_task_id"]) == (1, "48", "ta-1")
    assert len(set(record["reads_sha256"])) == 2                             # two raw reads, both kept by hash


def test_an_entry_without_a_marker_is_pre_marker_with_inventory_times_only():
    entries = [_entry(), _entry("ta-2", billed_seconds="40", start_utc="2026-10-24T12:00:01Z",
                                    end_utc="2026-10-24T12:00:41Z")]
    record = _record(entries)
    assert record["classes"] == {"ta-1": "marked", "ta-2": "pre_marker"}
    assert record["billed_seconds"] == "88" and record["attempts"] == 2


def test_the_reads_are_compared_by_membership_then_fields_then_canonical_order():
    entries = [_entry(), _entry("ta-2", billed_seconds="40", end_utc="2026-10-24T12:00:42Z")]
    assert _record(entries, second=list(reversed(entries)))["attempts"] == 2     # order alone is not a difference
    with _fails():
        _record(entries, second=entries[:1])                                     # membership
    with _fails():
        changed = {**entries[1], "billed_seconds": "41", "end_utc": "2026-10-24T12:00:43Z"}   # valid on its own
        _record(entries, second=[entries[0], changed])                           # one field differs


def test_no_result_needs_no_delivering_marker():
    assert _record(lines=[], delivering=None)["classes"] == {"ta-1": "pre_marker"}


# ---- I-3: the markers ----

@pytest.mark.parametrize("lines", [
    [_line("ta-9")],                                                            # a marker with no entry
    [_line(), _line()],                                                         # a repeated nonce
    [_line(), _line(nonce="0" * 31 + "1", task="ta-1")],
    [frame.marker_line(marker(run_id="reh-other"))],                            # a marker from another run
    [frame.marker_line(marker(fit="resnet50"))],
    [frame.MARKER_PREFIX + "{}"],
    [_line(function_call_id="fc-other")],                                       # disagrees with its entry
    [_line(input_id="in-other")],
])
def test_bad_markers_fail_closed(lines):
    with _fails():
        _record(lines=lines)


def test_the_delivering_marker_must_be_one_of_the_streamed_markers():
    flipped = {**marker(), "nonce": "1" * 32}                                   # cf. the header-flip frame test
    with _fails():
        _record(delivering=flipped)
    with _fails():
        _record(lines=[], delivering=marker())
    with _fails():
        _record(delivering={**marker(), "task_id": ""})
    two = [_entry(), _entry("ta-2", billed_seconds="40", end_utc="2026-10-24T12:00:42Z")]
    lines = [_line(), _line("ta-2", nonce="2" * 32)]
    assert _record(two, lines=lines, delivering=marker(task_id="ta-2", nonce="2" * 32))["delivering_task_id"] == "ta-2"


def test_marker_lines_are_selected_by_prefix_only():
    lines = ["noise", _line(), None, "  " + _line(), _line("ta-2")]
    assert inventory.marker_lines_from(lines, frame.MARKER_PREFIX) == [_line(), _line("ta-2")]


# ---- I-1: identity ----

@pytest.mark.parametrize("change", [
    {"app_id": "ap-other"}, {"function": "train"}, {"function_call_id": "fc-other"}, {"task_id": ""},
    {"task_id": "x" * 129}, {"input_id": 3}, {"created_utc": "2026-10-24T11:59:54Z"},
])
def test_identity_failures_are_accounting_failed(change):
    with _fails():
        _record([_entry(**change)], lines=[], delivering=None)


def test_the_created_time_may_be_up_to_five_seconds_before_t0_but_the_charged_start_may_not():
    entry = _entry(created_utc=_at(-5), start_utc=_at(0), end_utc=_at(48))
    assert _record([entry], lines=[], delivering=None)["attempts"] == 1
    for start in (-5, -1):                                                      # the tolerance is not a charge
        with _fails("provider_terms_contradicted"):
            _record([_entry(created_utc=_at(-5), start_utc=_at(start), end_utc=_at(start + 48))], lines=[],
                    delivering=None)


def test_one_read_holds_one_app_one_function_call_and_unique_task_ids():
    with _fails():
        inventory.read_inventory(_raw([_entry()], app_id="ap-other"), _expected())
    with _fails():
        inventory.read_inventory(_raw([_entry(), _entry()]), _expected())
    calls = [_entry(), _entry("ta-2", function_call_id="fc-second", billed_seconds="1", end_utc=_at(3))]
    with _fails():
        inventory.read_inventory(_raw(calls), _expected(call=None))
    assert len(inventory.read_inventory(_raw([_entry(function_call_id=None)]), _expected(call=None)).entries) == 1


# ---- I-2: lifecycle ----

@pytest.mark.parametrize("change", [
    {"end_utc": None}, {"termination_cause": None}, {"termination_cause": "vanished"},
    {"end_utc": "2026-10-24T12:00:01Z"},                                        # ends before it starts
    {"start_utc": "2026-10-24T12:00:00Z"},                                      # starts before it was created
    {"created_utc": "2026-10-24 12:00:01"}, {"end_utc": "2026-13-01T00:00:00Z"},
    {"billed_seconds": "1e2"}, {"billed_seconds": "-1"}, {"billed_seconds": 48},
])
def test_an_unended_or_malformed_entry_is_accounting_failed(change):
    with _fails():
        _record([_entry(**change)], lines=[], delivering=None)


def test_a_missing_or_extra_field_is_accounting_failed():
    missing = {key: value for key, value in _entry().items() if key != "billed_seconds"}
    for entry in (missing, {**_entry(), "region": "x"}, "ta-1", None):
        with _fails():
            _record([entry], lines=[], delivering=None)


def test_count_and_seconds_failures_are_an_envelope_breach():
    three = [_entry("ta-1"), _entry("ta-2"), _entry("ta-3")]
    with _fails("envelope_breach"):
        _record(three, lines=[], delivering=None)                                # more attempts than N = 2
    with _fails("envelope_breach"):
        _record([_entry(billed_seconds="105.000001")], lines=[], delivering=None)   # above P + S + T + L
    full = _entry(billed_seconds="105", end_utc=_at(107))
    assert _record([full], lines=[], delivering=None)["billed_seconds"] == "105"
    expected = _expected(p_s="10.5")                                             # 106 per attempt, X_f = 211
    two = [_entry("ta-1", billed_seconds="106", end_utc=_at(108)),
           _entry("ta-2", billed_seconds="106", end_utc=_at(108))]
    with _fails("envelope_breach"):
        _record(two, lines=[], delivering=None, expected=expected)               # the sum above X_f
    two[1].update(billed_seconds="105", end_utc=_at(107))
    assert _record(two, lines=[], delivering=None, expected=expected)["billed_seconds"] == "211"


@pytest.mark.parametrize("raw", [b"", b"[]", b'{"app_id":"ap-generated1","entries":[]} x', b'{"a":1.5}',
                                 b'{"app_id":"ap-generated1","app_id":"x","entries":[]}', b"\xff",
                                 b'{"app_id":"ap-generated1","entries":{}}'])
def test_a_read_that_is_not_strict_bounded_json_of_this_app_fails(raw):
    with _fails():
        inventory.read_inventory(raw, _expected())


def test_two_reads_are_required():
    with _fails():
        inventory.inventory_record([_raw([_entry()])], _expected(), [_line()], marker())
    record = inventory.inventory_record([_raw([_entry()])] * 3, _expected(), [_line()], marker())
    assert len(record["reads_sha256"]) == 3


def test_the_expected_identity_is_checked():
    t = read_terms()
    for app_id, call in (("", None), ("ap ok", None), (APP_ID, "")):
        with _fails():
            inventory.expected_for(run_id=RUN, fit=FIT, app_id=app_id, function_call_id=call, t0_utc=T0,
                                   lifecycle=terms.lifecycle(t, weights_length=100), terms=t)


# ---- R2 and C-2: the charged interval and the billing mapping ----

def test_the_charged_interval_may_end_at_t0_plus_h_and_not_one_second_later():
    h = _life().horizon_s
    at_h = _entry(created_utc=_at(h - 48), start_utc=_at(h - 48), end_utc=_at(h))
    assert _record([at_h], lines=[], delivering=None)["attempts"] == 1
    after = _entry(created_utc=_at(h - 47), start_utc=_at(h - 47), end_utc=_at(h + 1))
    with _fails("provider_terms_contradicted"):
        _record([after], lines=[], delivering=None)


def test_a_late_start_beyond_h_with_small_billed_seconds_is_refused_on_each_read():
    assert _life().horizon_s == 500                                             # the 1653 ruling's generated example
    late = _entry(created_utc="2026-10-24T12:08:21Z", start_utc="2026-10-24T12:08:21Z",
                  end_utc="2026-10-24T12:09:09Z", billed_seconds="48")
    with _fails("provider_terms_contradicted"):
        inventory.read_inventory(_raw([late]), _expected())                     # before any comparison
    with _fails("provider_terms_contradicted"):
        _record([late], lines=[], delivering=None)                              # two identical reads do not help


def test_an_interval_longer_than_one_attempt_is_refused_even_inside_h():
    per = _life().per_attempt_s
    exactly = _entry(end_utc=_at(2 + per), billed_seconds=str(per))
    assert _record([exactly], lines=[], delivering=None)["attempts"] == 1
    for billed in (str(per + 1), "48"):                                         # consistent or small billed seconds
        with _fails("provider_terms_contradicted"):
            _record([_entry(end_utc=_at(3 + per), billed_seconds=billed)], lines=[], delivering=None)


def test_without_a_stated_billing_mapping_nothing_is_accounted():
    with _fails("accounting_unmapped"):
        inventory.read_inventory(_raw([_entry()]), _expected(billing=None))
    with _fails("accounting_unmapped"):
        _record(expected=_expected(billing=None))
    for bad in ("exact", EXACT_ELAPSED.accepts, _mapping(EXACT_ELAPSED.accepts, name="Bad Name"),
                inventory.BillingMapping("generated", True, "0" * 64, EXACT_ELAPSED.accepts),
                inventory.BillingMapping("generated", 1, "not a digest", EXACT_ELAPSED.accepts),
                inventory.BillingMapping("generated", 1, "0" * 64, None)):
        with _fails("accounting_unmapped"):
            _expected(billing=bad)


def test_billed_seconds_the_mapping_does_not_give_are_refused():
    with _fails():
        _record([_entry(billed_seconds="1")], lines=[], delivering=None)        # small billed, long interval

    def raises(*args):
        raise ValueError("generated")

    def mutates(entry, *args):
        entry["billed_seconds"] = "0"
        return False

    for accepts in (lambda *args: False, lambda *args: 1, lambda *args: None, raises, mutates):   # only True accepts
        with _fails():
            _record(expected=_expected(billing=_mapping(accepts)))
    seen = []
    record = _record(expected=_expected(billing=_mapping(lambda entry, *args: seen.append(entry) or True)))
    seen[0]["billed_seconds"] = "999"                                           # the mapping got a copy
    assert record["entries"][0]["billed_seconds"] == "48"


# ---- I-4: cost ----

def _cost(items, *, rate=Decimal("0.0006"), rounding=Decimal("0.01")):
    return inventory.reconcile_cost(_record(), items, terms_basis=read_terms().basis_record(), rate_usd_per_s=rate,
                                    rounding_usd=rounding)


def test_the_compute_charge_reconciles_within_the_stated_rounding():
    cost = _cost({"compute": "0.0288", "egress": "0.002"})
    assert (cost["expected_compute_usd"], cost["difference_usd"], cost["actual_total_usd"]) == ("0.0288", "0.0000",
                                                                                               "0.0308")
    assert _cost({"compute": "0.0388"})["difference_usd"] == "0.0100"             # exactly the rounding
    with _fails():
        _cost({"compute": "0.0389"})
    with _fails():
        _cost({"compute": "0.0188"}, rounding=Decimal("0.009999"))


def test_bad_charges_fail_and_an_over_ceiling_total_is_a_breach():
    for items in ({"egress": "0.01"}, {"compute": 0.0288}, {"compute": "1e-2"}, {"compute": "0.0288", "bad name": "0"},
                  ["compute"]):
        with _fails():
            _cost(items)
    with _fails("envelope_breach"):
        _cost({"compute": "0.0288", "retention": "2.4713"})
    assert _cost({"compute": "0.0288", "retention": "2.4712"})["actual_total_usd"] == "2.5000"
    for rate, rounding in ((0.0006, Decimal("0.01")), (Decimal(0), Decimal("0.01")),
                           (Decimal("0.0006"), Decimal("-0.01"))):
        with _fails("money_invalid"):
            _cost({"compute": "0.0288"}, rate=rate, rounding=rounding)
