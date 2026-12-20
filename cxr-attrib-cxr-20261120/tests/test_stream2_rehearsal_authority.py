"""Generated controls of the checked authority (R1; N-4; sections 1 to 5 of the 1729 rulings).

The checked context and its evidence, the boundaries that are unavailable by default, each grant's stable reason, the
App-lookup identity, the stop, inventory, retention, cost and closure bindings, the writers' gating and the orphan
case. Every term, record, read, charge, row and clock here is generated; nothing is a provider statement."""
from __future__ import annotations

import dataclasses
import json
from decimal import Decimal
from types import SimpleNamespace

import pytest
from stream2_rehearsal_fixtures import (
    APP_ID,
    APP_NAME,
    CAP,
    CLOUD_RAW,
    FIT,
    GENERATED_COMMIT,
    PROCESS,
    RUN,
    T0_S,
    WAVE,
    WEIGHTS,
    Clockwork,
    Fit,
    at,
    checked_inputs,
    evidence,
    fit_context,
    frame_reads,
    generated,
    good_weight_frame,
    marker,
    terms_raw,
)

from cxr_audit.cloud import rehearsal_authority as authority
from cxr_audit.cloud import rehearsal_frame as frame
from cxr_audit.cloud import rehearsal_inventory as inventory
from cxr_audit.cloud import rehearsal_journal as journal
from cxr_audit.cloud import rehearsal_store as store
from cxr_audit.cloud import rehearsal_terms as terms

FILES = journal.FILES


def refuses(reason):
    return pytest.raises(terms.RehearsalRefusal, match=f"^{reason}:")


def reason(result, name):
    grant = result.grants[name]
    return None if grant.granted else grant.reason


def rewrite(subject, name, /, **fields):
    """Change one generated record's fields and keep its canonical form; never a production repair."""
    doc = json.loads(subject.raw(name))
    doc.update(fields)
    (subject.journal / name).write_bytes(terms.canonical_bytes(doc, newline=True))
    return doc


def raises(*_):
    raise RuntimeError("generated boundary failure")


# ---- the checked context ----

def test_the_context_is_derived_from_its_exact_evidence():
    ctx = fit_context(checked_inputs(Clockwork()))
    ev = evidence()
    raw = terms_raw()
    assert (ctx.wave_id, ctx.app_name, ctx.accepted_commit) == (WAVE, APP_NAME, GENERATED_COMMIT)
    assert dict(ctx.evidence) == {"terms_sha256": terms.sha256_hex(raw), "cloud_config_sha256": terms.CLOUD_CONFIG_SHA256,
                                  "go_ahead_sha256": terms.sha256_hex(ev["go_ahead"]),
                                  "ledger_row_sha256": terms.sha256_hex(ev["ledger_row"]),
                                  "rate_entry_sha256": terms.sha256_hex(ev["rate"]),
                                  "accepted_source_sha256": terms.sha256_hex(ev["source"])}
    assert ctx.envelope.rate_usd_per_s == Decimal("0.0007")        # the fresh entry is above the configured rate
    record = ctx.j0_record()
    assert record["schema"] == authority.J0_SCHEMA and record["weights_length"] == len(WEIGHTS)
    assert record["not_after_utc"] == at(terms.D_CLIENT) and record["envelope"] == ctx.envelope.to_record()
    assert ctx.j0_bytes() == terms.canonical_bytes(record, newline=True)


@pytest.mark.parametrize("name", ["go_ahead", "rate", "ledger_row", "accepted_source"])
def test_each_context_boundary_is_unavailable_failing_or_mistyped(name):
    with refuses("authority_unavailable"):
        fit_context(checked_inputs(Clockwork(), **{name: None}))
    with refuses("boundary_failed"):
        fit_context(checked_inputs(Clockwork(), **{name: raises}))
    with refuses("boundary_invalid"):
        fit_context(checked_inputs(Clockwork(), **{name: lambda raw: {"generated": True}}))


@pytest.mark.parametrize(("overrides", "expected"), [
    ({"go_ahead": {"run_id": "reh-other"}}, "go_ahead_missing"),
    ({"go_ahead": {"waves": {"resnet50": ["REH-20261024T120000Z-resnet50",
                                          "cxr-reh-20261024T120000Z-resnet50-0a1b2c3d"]}}}, "go_ahead_missing"),
    ({"go_ahead": {"waves": {FIT: ["REH-20261024T120000Z-resnet50", APP_NAME]}}}, "go_ahead_invalid"),
    ({"go_ahead": {"waves": {FIT: [WAVE]}}}, "go_ahead_invalid"),
    ({"ledger_row": {"app_name": "cxr-reh-20261024T120000Z-convnext_tiny-ffffffff"}}, "ledger_row_unbound"),
    ({"ledger_row": {"wave_id": "REH-20261024T120000Z-convnext_tiny-p2"}}, "ledger_row_unbound"),
    ({"ledger_row": {"recorded_utc": at(1)}}, "j0_time_unproved"),
    ({"ledger_row": {"projected_usd": "0.1729"}}, "ledger_reservation_short"),
    ({"source": {"commit": "f" * 64}}, "source_invalid"),
    ({"rate": {"observed_date": "2026-10-23"}}, "rate_stale"),
])
def test_the_context_refuses_evidence_that_does_not_name_this_fit(overrides, expected):
    with refuses(expected):
        fit_context(checked_inputs(Clockwork()), evidence_overrides=overrides)


def test_empty_evidence_bytes_refuse_before_any_boundary():
    ev, raw = evidence(), terms_raw()
    with refuses("evidence_invalid"):
        authority.fit_context(run_id=RUN, fit=FIT, t0_utc=at(0), weights_length=len(WEIGHTS),
                              cloud_raw=CLOUD_RAW, terms_raw=raw, terms_sha256=terms.sha256_hex(raw),
                              go_ahead_raw=b"", ledger_row_raw=ev["ledger_row"], source_raw=ev["source"],
                              rate_raw=ev["rate"], inputs=checked_inputs(Clockwork()))


def test_authorize_refuses_an_unchecked_context_untyped_boundaries_and_another_layout(tmp_path):
    fit = Fit(tmp_path)
    fit.at_j2()
    values = {f.name: getattr(fit.ctx, f.name) for f in dataclasses.fields(fit.ctx) if f.name != "checked"}
    with refuses("context_unchecked"):
        authority.authorize(fit.paths, context=authority.FitContext(**values), inputs=fit.inputs,
                            readers=fit.readers)
    with refuses("authority_unavailable"):
        authority.authorize(fit.paths, context=fit.ctx, inputs=object(), readers=fit.readers)
    with refuses("paths_invalid"):
        authority.authorize(store.fit_paths(tmp_path, RUN, "resnet50"), context=fit.ctx, inputs=fit.inputs,
                            readers=fit.readers)


# ---- unavailable by default ----

def test_production_defaults_supply_no_boundary_and_grant_nothing(tmp_path):
    for empty in (authority.CheckedInputs(), authority.ProviderReaders()):
        assert all(getattr(empty, f.name) is None for f in dataclasses.fields(empty))
    fit = Fit(tmp_path)
    fit.closed()
    result = authority.authorize(fit.paths, context=fit.ctx, inputs=authority.CheckedInputs(),
                                 readers=authority.ProviderReaders())
    assert not any(grant.granted for grant in result.grants.values())
    assert reason(result, "j0") == "authority_unavailable" and reason(result, "identity") == "j0_withheld"
    result = authority.authorize(fit.paths, context=fit.ctx, inputs=fit.inputs, readers=authority.ProviderReaders())
    assert all(result.granted(name) for name in ("j0", "identity", "publication", "outcome"))
    assert reason(result, "stopped") == "authority_unavailable" and reason(result, "closed") == "cost_withheld"


@pytest.mark.parametrize(("holder", "name", "grant", "expected"), [
    ("readers", "stopped", "stopped", "authority_unavailable"),
    ("readers", "inventory", "accounted", "authority_unavailable"),
    ("readers", "billing", "accounted", "accounting_unmapped"),
    ("readers", "retention", "retention", "authority_unavailable"),
    ("inputs", "capture", "j0", "authority_unavailable"),
    ("inputs", "cost", "cost", "authority_unavailable"),
    ("inputs", "run_money", "cost", "authority_unavailable"),
    ("inputs", "reconciled_row", "closed", "authority_unavailable"),
    ("inputs", "clock", "cost", "authority_unavailable"),           # N-1: the cost record is judged by the clock
])
def test_each_missing_boundary_withholds_its_own_grant_with_a_stable_reason(tmp_path, holder, name, grant, expected):
    fit = Fit(tmp_path)
    fit.closed()
    setattr(fit, holder, dataclasses.replace(getattr(fit, holder), **{name: None}))
    result = fit.authorize()
    assert reason(result, grant) == expected and not result.granted("closed")


@pytest.mark.parametrize(("holder", "name", "grant"), [
    ("readers", "stopped", "stopped"), ("readers", "inventory", "accounted"), ("readers", "retention", "retention"),
    ("inputs", "capture", "j0"), ("inputs", "cost", "cost"), ("inputs", "reconciled_row", "closed"),
])
def test_a_raising_or_mistyped_boundary_grants_nothing(tmp_path, holder, name, grant):
    fit = Fit(tmp_path)
    fit.closed()
    setattr(fit, holder, dataclasses.replace(getattr(fit, holder), **{name: raises}))
    assert reason(fit.authorize(), grant) == "boundary_failed"
    setattr(fit, holder, dataclasses.replace(getattr(fit, holder), **{name: lambda *args: "generated"}))
    assert reason(fit.authorize(), grant) == "boundary_invalid"


@pytest.mark.parametrize("accepts", [lambda *args: False, lambda *args: 1, raises])
def test_a_billing_mapping_that_does_not_accept_exactly_fails_accounting(tmp_path, accepts):
    fit = Fit(tmp_path)
    fit.closed()
    mapping = inventory.BillingMapping("generated_other", 1, "a" * 64, accepts)
    fit.readers = dataclasses.replace(fit.readers, billing=mapping)
    assert reason(fit.authorize(), "accounted") == "accounting_failed"


# ---- J0, J1 and J2 ----

def test_a_consistent_chain_from_other_evidence_is_never_validated(tmp_path):
    """Every record is internally consistent and bound, but J0 derives from another rate entry than the checked one."""
    fit = Fit(tmp_path)
    checked = fit.ctx
    fit.ctx = fit_context(fit.inputs, evidence_overrides={"rate": {"usd_per_s": "0.0008"}})
    fit.live()
    fit.stop()
    fit.account()
    fit.retain()
    fit.cost(items={"compute": "0.0384"})
    fit.close()
    assert fit.authorize().granted("closed")                         # under the context it was written for
    fit.ctx = checked
    result = fit.authorize()
    assert reason(result, "j0") == "j0_unvalidated" and not any(grant.granted for grant in result.grants.values())


@pytest.mark.parametrize(("change", "expected"), [("absent", "j0_absent"), ("truncated", "j0_unvalidated"),
                                                  ("early", "j0_time_unproved")])
def test_j0_is_the_checked_intent_captured_at_or_after_t0(tmp_path, change, expected):
    fit = Fit(tmp_path)
    fit.at_j2()
    path = fit.journal / FILES["J0"]
    if change == "absent":
        path.unlink()
    elif change == "truncated":
        path.write_bytes(path.read_bytes()[:-2] + b"\n")
    else:
        fit.work.set(FILES["J0"], -1)
    result = fit.authorize()
    assert reason(result, "j0") == expected and reason(result, "publication") is not None


@pytest.mark.parametrize("fields", [
    {"j0_sha256": "0" * 64}, {"pid": True}, {"pid": 0}, {"process_start": 777}, {"boot_scope": "generated"},
    {"boot_scope": None}, {"pid_namespace": "pid:[0]"}, {"argv": []}, {"argv": [1]}, {"argv": "modal"},
    {"extra": 1}, {"fit": "resnet50"}, {"schema": "cxr_audit.rehearsal_process/2"},
])
def test_a_present_j1_that_is_not_this_j0s_exact_process_record_is_a_gap(tmp_path, fields):
    fit = Fit(tmp_path)
    fit.at_j2()
    rewrite(fit, FILES["J1"], **fields)
    result = fit.authorize()
    assert result.state.survivors == (FILES["J1"],)
    assert result.granted("identity") and reason(result, "publication") == "journal_gap"


@pytest.mark.parametrize(("fields", "expected"), [
    ({"j0_sha256": "0" * 64}, "j2_invalid"), ({"app_name": "cxr-reh-20261024T120000Z-convnext_tiny-ffffffff"},
                                              "j2_invalid"),
    ({"app_id": "bad id"}, "j2_invalid"), ({"app_id": 7}, "j2_invalid"), ({"app_id": None}, "j2_invalid"),
    ({"run_id": "reh-other"}, "record_invalid"), ({"schema": "cxr_audit.rehearsal_app/2"}, "record_invalid"),
])
def test_j2_must_name_this_j0s_app(tmp_path, fields, expected):
    fit = Fit(tmp_path)
    fit.at_j2()
    rewrite(fit, FILES["J2"], **fields)
    result = fit.authorize()
    assert reason(result, "identity") == expected and reason(result, "publication") == "identity_withheld"
    with refuses("identity_withheld"):
        fit.receive()


def test_a_non_canonical_record_is_invalid(tmp_path):
    fit = Fit(tmp_path)
    fit.at_j2()
    doc = json.loads(fit.raw(FILES["J2"]))
    (fit.journal / FILES["J2"]).write_bytes(json.dumps(doc, indent=1).encode() + b"\n")
    assert reason(fit.authorize(), "identity") == "record_invalid"


# ---- the App lookup ----

def lookup(fit, *, kind="recovered", apps=None, offsets=(10, 70), app_id=APP_ID, reads=None):
    names = [journal.numbered_name("APPR", n) for n in range(1, len(offsets) + 1)]
    if apps is None:
        apps = [{"app_id": APP_ID, "name": APP_NAME, "created_utc": at(-5)}]
    for name, offset in zip(names, offsets):
        fit.put(name, generated({"apps": apps}), offset)
    fit.record("LOOKUP", journal.APP_LOOKUP[kind], j0_sha256=fit.sha(FILES["J0"]), kind=kind,
               app_id=app_id if kind == "recovered" else None,
               reads=[fit.ref(name) for name in names] if reads is None else reads)


def test_a_recovered_lookup_supports_the_whole_recovery_closure(tmp_path):
    fit = Fit(tmp_path, listing_complete=True)
    fit.j0()
    lookup(fit)
    assert journal.recovery_outcome(fit.scan()) == "client_lost_before_app_id"
    fit.outcome("client_lost_before_app_id", "recovery")
    fit.stop()
    fit.account(entries=[], delivering=None)
    fit.retain()
    fit.cost(items={"compute": "0"})
    fit.close()
    result = fit.authorize()
    assert result.identity_source == "lookup" and result.app_id == APP_ID
    assert all(result.granted(name) for name in authority.GRANTS)


@pytest.mark.parametrize(("kwargs", "terms_overrides", "expected"), [
    ({}, {"listing_complete": False}, "listing_unproved"),
    ({}, {"listing_complete": True, "listing_settle_s": None}, "listing_unproved"),
    ({"offsets": (10, 69)}, {"listing_complete": True}, "lookup_timing"),
    ({"offsets": (-1, 70)}, {"listing_complete": True}, "lookup_timing"),       # a read captured before J0
    ({"kind": "absent", "apps": []}, {"listing_complete": True}, "identity_absent"),
    ({"kind": "ambiguous", "apps": []}, {"listing_complete": True}, "identity_ambiguous"),
    ({"apps": []}, {"listing_complete": True}, "identity_ambiguous"),
    ({"apps": [{"app_id": APP_ID, "name": APP_NAME, "created_utc": at(-5)},
               {"app_id": "ap-generated2", "name": APP_NAME, "created_utc": at(-4)}]},
     {"listing_complete": True}, "identity_ambiguous"),
    ({"app_id": "ap-generated2"}, {"listing_complete": True}, "lookup_invalid"),
    ({"apps": [{"app_id": APP_ID, "name": APP_NAME, "created_utc": at(-3600)}]}, {"listing_complete": True},
     "lookup_invalid"),
    ({"reads": []}, {"listing_complete": True}, "lookup_invalid"),
])
def test_a_lookup_is_an_identity_only_when_every_read_proves_one_app(tmp_path, kwargs, terms_overrides, expected):
    fit = Fit(tmp_path, **terms_overrides)
    fit.j0(offset=0)
    lookup(fit, **kwargs)
    assert reason(fit.authorize(), "identity") == expected


# ---- the stop ----

def test_a_stop_proof_needs_the_reader_to_show_this_app_stopped(tmp_path):
    fit = Fit(tmp_path)
    fit.live()
    fit.stop(rounds=2)
    assert fit.authorize().granted("stopped")
    other = Fit(tmp_path / "running")
    other.live()
    other.stop(state="running")
    assert reason(other.authorize(), "stopped") == "stop_unproved"


def test_stop_unproved_is_terminal_and_must_bind_every_round(tmp_path):
    fit = Fit(tmp_path)
    fit.live()
    identity, outcome = fit.sha(FILES["J2"]), fit.sha(FILES["J6"])
    for n in (1, 2):
        fit.record("J7I", journal.numbered_name("J7I", n), round=n, app_id=APP_ID, identity_sha256=identity,
                   branch="after_outcome", outcome_sha256=outcome)
    fit.put(journal.numbered_name("J7R", 2), generated({"app_id": APP_ID, "state": "running"}))
    intents = [fit.sha(journal.numbered_name("J7I", n)) for n in (1, 2)]
    raws = [{"round": 1, "sha256": None}, {"round": 2, "sha256": fit.sha(journal.numbered_name("J7R", 2))}]
    fit.record("J8U", FILES["J8U"], intents=intents, raws=raws, reason="generated: not proved stopped")
    for name, offset in ((journal.numbered_name("J7I", 1), 170), (journal.numbered_name("J7I", 2), 180),
                         (journal.numbered_name("J7R", 2), 190)):
        fit.work.set(name, offset)
    assert reason(fit.authorize(), "stopped") == "stop_unproved"
    rewrite(fit, FILES["J8U"], raws=[raws[1]])
    assert reason(fit.authorize(), "stopped") == "stop_unbound"


def test_the_stop_branch_must_match_the_outcome_grant(tmp_path):
    fit = Fit(tmp_path)
    fit.live()
    fit.stop(branch="safety")                                       # an outcome is granted: no safety branch
    assert reason(fit.authorize(), "stopped") == "stop_unbound"
    gap = Fit(tmp_path / "gap")
    gap.at_j2()
    gap.put("stray.json", b"generated survivor")
    gap.record("J7I", journal.numbered_name("J7I", 1), round=1, app_id=APP_ID, identity_sha256=gap.sha(FILES["J2"]),
               branch="after_outcome", outcome_sha256="0" * 64)
    assert reason(gap.authorize(), "stopped") == "stop_unbound"


# ---- accounting, retention, cost and closure ----

def test_an_apparently_complete_chain_with_an_invalid_inventory_never_closes(tmp_path):
    fit = Fit(tmp_path)
    fit.live()
    fit.stop()
    fit.account()
    rewrite(fit, FILES["J9"], marker_lines=[])                        # every later record binds the changed J9
    fit.retain()
    fit.cost()
    fit.close()
    state = fit.scan()
    assert "J12" in state.events and FILES["J12"] not in state.survivors and not state.gap
    result = fit.authorize()
    assert reason(result, "accounted") == "inventory_unbound" and reason(result, "closed") == "cost_withheld"


def test_inventory_reads_lie_after_the_horizon(tmp_path):
    fit = Fit(tmp_path, inventory_settle_s="60")
    fit.live()
    fit.stop()                                                       # J8 at t0 + 200
    fit.account(offsets=(300, 360))                                  # J8 + Z and Z apart hold; t0 + H = 500 does not
    assert reason(fit.authorize(), "accounted") == "inventory_timing"


@pytest.mark.parametrize(("end", "granted"), [(1000, True), (3000, False)])
def test_a_passed_retention_end_is_judged_by_the_trusted_clock(tmp_path, end, granted):
    fit = Fit(tmp_path)
    fit.live()
    fit.stop()
    fit.account()
    fit.retain(closed_by="retention_end_passed", end=at(end))
    fit.work.now = T0_S + 2000
    assert reason(fit.authorize(), "retention") == (None if granted else "retention_open")


def test_retention_items_must_be_closed_as_their_evidence_states(tmp_path):
    fit = Fit(tmp_path)
    fit.live()
    fit.stop()
    fit.account()
    doc = fit.retain()
    items = [{**doc["items"][0], "closed_by": "retention_end_passed"}, *doc["items"][1:]]
    rewrite(fit, FILES["J10"], items=items)
    assert reason(fit.authorize(), "retention") == "retention_unproved"
    rewrite(fit, FILES["J10"], items=doc["items"][1:])
    assert reason(fit.authorize(), "retention") == "retention_unbound"


def test_an_unreferenced_retention_evidence_file_is_unbound(tmp_path):
    fit = Fit(tmp_path)
    fit.live()
    fit.stop()
    fit.account()
    fit.retain()
    fit.put(journal.numbered_name("J10R", 2), generated({"items": {}}))
    assert reason(fit.authorize(), "retention") == "retention_unbound"


def test_the_cost_follows_the_last_charged_end_and_matches_its_evidence(tmp_path):
    fit = Fit(tmp_path)
    fit.live()
    fit.stop()
    fit.account()
    fit.retain()
    fit.cost(recorded=40)                                            # before the generated charged end at t0 + 51
    assert reason(fit.authorize(), "cost") == "cost_timing"
    other = Fit(tmp_path / "other")
    other.live()
    other.stop()
    other.account()
    other.retain()
    doc = other.cost()
    rewrite(other, FILES["J11"], core={**doc["core"], "actual_total_usd": "0.0001"})
    assert reason(other.authorize(), "cost") == "cost_unbound"


@pytest.mark.parametrize(("kwargs", "expected"), [
    ({"actual": "0.0337"}, "closure_unbound"),
    ({"recorded": 1650}, "closure_timing"),                         # reconciled before J11 was captured
    ({"utc": 1750, "recorded": 1800}, "closure_timing"),            # closure before the reconciled row
    ({"utc": 1900, "now": 1899}, "closure_future_dated"),
])
def test_closure_binds_the_reconciled_row_and_the_trusted_time(tmp_path, kwargs, expected):
    fit = Fit(tmp_path)
    fit.live()
    fit.stop()
    fit.account()
    fit.retain()
    fit.cost()
    fit.close(**kwargs)
    assert reason(fit.authorize(), "closed") == expected


def test_a_contradicted_fit_is_terminal_and_unclosed(tmp_path):
    fit = Fit(tmp_path)
    fit.at_j2()
    fit.outcome("provider_terms_contradicted")
    fit.stop()
    fit.account(entries=[], delivering=None)
    fit.retain()
    fit.cost(items={"compute": "0"})
    result = fit.authorize()
    assert result.granted("cost") and reason(result, "closed") == "provider_terms_contradicted"


def test_a_recognized_partial_blocks_closure_with_its_reason(tmp_path):
    fit = Fit(tmp_path)
    fit.closed()
    with open(fit.journal / f".{FILES['J12']}.7.0123456789abcdef.part", "xb") as handle:
        handle.write(b"generated interrupted staging")
    assert reason(fit.authorize(), "closed") == "partials_unresolved"


# ---- recovery listings, observations and the publication state ----

def test_recovery_records_are_exact_and_bind_what_they_cite(tmp_path):
    fit = Fit(tmp_path)
    fit.at_j2()
    fit.record("LIST", journal.numbered_name("LIST", 1), n=1, files=sorted(fit.scan().files), partials=[])
    fit.record("OBS", journal.numbered_name("OBS", 1), n=1, note="generated observation",
               refs=[fit.ref(FILES["J2"])])
    assert fit.authorize().granted("publication")
    rewrite(fit, journal.numbered_name("OBS", 1), refs=[{"name": FILES["J2"], "sha256": "0" * 64}])
    assert reason(fit.authorize(), "publication") == "record_invalid"
    rewrite(fit, journal.numbered_name("OBS", 1), refs=[], n=2)
    assert reason(fit.authorize(), "publication") == "record_invalid"


# ---- the writers ----

def test_writers_need_this_layout_their_own_lock_and_the_publication_grant(tmp_path):
    fit = Fit(tmp_path)
    fit.at_j2()
    with refuses("paths_invalid"):
        authority.record_received(store.fit_paths(tmp_path, RUN, "resnet50"), received=good_weight_frame(),
                                  **fit.kw())
    store.release_lock(fit.own, "at_or_after_L1")
    with refuses("lock_not_held"):
        fit.receive()
    fit.own = store.acquire_lock(fit.paths.locks, "rehearse", process=PROCESS)
    (fit.journal / FILES["J0"]).write_bytes(fit.raw(FILES["J0"])[:-2] + b"\n")
    assert reason(fit.authorize(), "j0") == "j0_unvalidated"
    with refuses("journal_gap"):                                     # J1 no longer binds a readable J0
        fit.receive()
    assert not (fit.journal / FILES["J3"]).exists()


def test_only_the_rederived_weights_frame_is_published(tmp_path):
    fit = Fit(tmp_path)
    fit.at_j2()
    raw, _ = fit.receive()
    _, j3v_raw, _ = fit.validate(raw)
    other = frame.weight_frame(run_id=RUN, fit=FIT, marker=marker(nonce="0" * 31 + "2"), weights=WEIGHTS, f_cap=CAP)
    forged = frame.verify_frame(other, f_cap=CAP, run_id=RUN, fit=FIT)
    with refuses("outputs_invalid"):
        fit.publish(forged, j3v_raw)
    assert not (fit.journal / "outputs").exists()


def test_the_publication_state_follows_only_its_recovery_outcome(tmp_path):
    fit = Fit(tmp_path)
    fit.live()
    with refuses("journal_gap"):
        authority.write_publication_state(fit.paths, **fit.kw())
    other = Fit(tmp_path / "early")
    other.at_j2()
    other.receive()
    with refuses("outcome_absent"):
        authority.write_publication_state(other.paths, **other.kw())


# ---- the orphan case ----

def test_orphan_status_needs_this_fits_rows_and_a_validated_j0(tmp_path):
    fit = Fit(tmp_path)
    rows = [{"run_id": RUN, "wave_id": WAVE, "action": "wave_submitted"}]
    assert authority.orphan_status(rows, None, run_id=RUN, fit=FIT) == "orphan_reservation"
    fit.j0()
    result = fit.authorize()
    assert authority.orphan_status(rows, result, run_id=RUN, fit=FIT) is None
    other_rows = [{"run_id": RUN, "wave_id": "REH-20261024T120000Z-resnet50", "action": "wave_submitted"}]
    assert authority.orphan_status(other_rows, None, run_id=RUN, fit=FIT) is None
    with refuses("authority_invalid"):
        authority.orphan_status(rows, dataclasses.replace(result, fit="resnet50"), run_id=RUN, fit=FIT)


# ---- the 2121 corrections ----

n = journal.numbered_name


def to_cost(fit, **cost):
    fit.live()
    fit.stop()
    fit.account()
    fit.retain()
    return fit.cost(**cost)


@pytest.mark.parametrize(("rounding", "items", "expected"), [
    ("0.01", {"compute": "0.0336", "retention": "0.50"}, "envelope_breach"),     # retention only; under both US$ caps
    ("0.01", {"compute": "0.0336", "retention": "0.001001"}, "envelope_breach"),  # just over B_ret,f
    ("0.01", {"compute": "0.0336", "egress": "0.025001"}, "envelope_breach"),     # just over E_f
    ("0.01", {"compute": "0.0336", "other_fees": "0.000001"}, "envelope_breach"),  # the other-fee bound is 0
    ("0.01", {"compute": "0.0336", "storage": "0.0001"}, "cost_item_unmapped"),
    ("0.2", {"compute": "0.147", "egress": "0.025", "retention": "0.001"}, None),  # the total at the envelope exactly
    ("0.2", {"compute": "0.2"}, "envelope_breach"),          # within rounding of billed * r, but over the total
])
def test_actual_charges_stay_within_the_admitted_per_fit_envelope(tmp_path, rounding, items, expected):
    fit = Fit(tmp_path, cost_rounding_usd=rounding)
    assert (fit.ctx.envelope.compute_usd, fit.ctx.envelope.egress_usd, fit.ctx.envelope.retention_usd,
            fit.ctx.envelope.other_fees_usd, fit.ctx.envelope.total_usd) == (
        Decimal("0.147"), Decimal("0.025"), Decimal("0.001"), Decimal(0), Decimal("0.173"))
    to_cost(fit, items=items)
    result = fit.authorize()
    assert reason(result, "cost") == expected
    if expected is not None:
        assert reason(result, "closed") == "cost_withheld" and (fit.journal / FILES["J11"]).exists()


@pytest.mark.parametrize(("prior", "expected"), [("4.9664", None), ("4.9665", "envelope_breach")])
def test_the_run_total_is_kept_beside_the_per_fit_bound(tmp_path, prior, expected):
    fit = Fit(tmp_path)
    to_cost(fit, prior=(prior,))                                      # this fit's actual total is 0.0336
    assert reason(fit.authorize(), "cost") == expected


@pytest.mark.parametrize(("recorded", "j11", "now", "expected"), [
    (1700, 1700, 1700, None),                                       # equal instants are in order
    (1701, 1700, 2000, "cost_timing"),                              # the cost is dated after J11's capture
    (1600, 2100, 2000, "cost_timing"),                              # J11 was captured after the trusted clock
])
def test_the_cost_record_lies_between_its_charges_and_the_trusted_clock(tmp_path, recorded, j11, now, expected):
    fit = Fit(tmp_path)
    to_cost(fit, recorded=recorded, offset=j11)
    fit.work.now = T0_S + now
    assert reason(fit.authorize(), "cost") == expected


def test_a_malformed_j1_is_a_retained_gap_and_never_vetoes_the_safety_path(tmp_path):
    fit = Fit(tmp_path)
    fit.at_j2()
    rewrite(fit, FILES["J1"], pid=True)                              # no other gap
    original = fit.raw(FILES["J1"])
    assert fit.scan().survivors == (FILES["J1"],)
    result = fit.authorize()
    assert result.granted("identity") and reason(result, "publication") == "journal_gap"
    with refuses("journal_gap"):
        fit.outcome("client_lost_after_app_id", "recovery")
    fit.stop(branch="safety")
    fit.account(entries=[], delivering=None)
    result = fit.authorize()
    assert result.granted("stopped") and result.granted("accounted")
    assert not result.granted("outcome") and not result.granted("closed")
    assert fit.raw(FILES["J1"]) == original and FILES["J1"] not in result.grants["identity"].evidence


@pytest.mark.parametrize("field", ["envelope", "weights_length", "evidence", "terms"])
def test_a_replaced_context_is_unchecked_before_any_writer_io(tmp_path, field):
    fit = Fit(tmp_path)
    fit.at_j2()
    values = {"envelope": dataclasses.replace(fit.ctx.envelope, total_usd=Decimal("0.5")),
              "weights_length": len(WEIGHTS) - 1, "evidence": {**fit.ctx.evidence, "rate_entry_sha256": "0" * 64},
              "terms": dataclasses.replace(fit.ctx.terms, listing_complete=True)}
    derived = dataclasses.replace(fit.ctx, **{field: values[field]})
    assert derived.checked is None and fit.ctx.checked is not None
    with refuses("context_unchecked"):
        authority.authorize(fit.paths, context=derived, inputs=fit.inputs, readers=fit.readers)
    with refuses("context_unchecked"):
        authority.record_received(fit.paths, received=good_weight_frame(), **{**fit.kw(), "context": derived})
    assert not (fit.journal / FILES["J3"]).exists() and not (fit.journal / "received").exists()
    with pytest.raises(ValueError):
        dataclasses.replace(fit.ctx, checked=object())               # the marker is not a copyable field


@pytest.mark.parametrize("weights", [WEIGHTS[:-1], WEIGHTS + b"x"])
def test_a_weights_frame_of_another_length_takes_the_payload_refused_branch(tmp_path, weights):
    fit = Fit(tmp_path)
    fit.at_j2()
    received = frame.weight_frame(run_id=RUN, fit=FIT, marker=marker(), weights=weights, f_cap=CAP)
    raw, _ = fit.receive(received)
    verified, j3v_raw, doc = fit.validate(raw)
    assert verified is None and (doc["outcome"], doc["step"], doc["reason"], doc["frame"]) == (
        "refused", 7, "frame_weights_length", None)
    with refuses("outputs_invalid"):
        fit.publish(frame.verify_frame(received, f_cap=CAP, run_id=RUN, fit=FIT), j3v_raw)
    fit.outcome("payload_refused")
    fit.stop()
    fit.account(entries=[], delivering=None)
    fit.retain()
    fit.cost(items={"compute": "0"})
    fit.close()
    result = fit.authorize()
    assert result.granted("closed") and result.validation is None and not (fit.journal / "outputs").exists()


def test_a_gap_free_round_trip_still_admits_the_exact_weight_length(tmp_path):
    fit = Fit(tmp_path)
    fit.closed()
    assert fit.authorize().validation["weights_length"] == fit.ctx.weights_length == len(WEIGHTS)


@pytest.mark.parametrize("target", ["J7I", "J8", "J8U", "LIST", "OBS"])
def test_true_is_never_a_round_or_a_counter(tmp_path, target):
    fit = Fit(tmp_path)
    if target in ("LIST", "OBS"):
        fit.at_j2()
        if target == "LIST":
            fit.record("LIST", n("LIST", 1), n=True, files=[], partials=[])
        else:
            fit.record("OBS", n("OBS", 1), n=True, note="generated observation", refs=[])
        assert reason(fit.authorize(), "publication") == "record_invalid"
        return
    fit.live()
    if target == "J8U":
        identity, outcome = fit.sha(FILES["J2"]), fit.sha(FILES["J6"])
        fit.record("J7I", n("J7I", 1), 180, round=1, app_id=APP_ID, identity_sha256=identity, branch="after_outcome",
                   outcome_sha256=outcome)
        fit.record("J8U", FILES["J8U"], intents=[fit.sha(n("J7I", 1))], raws=[{"round": True, "sha256": None}],
                   reason="generated: not proved stopped")
    else:
        fit.stop()
        rewrite(fit, n("J7I", 1), round=True)
        rewrite(fit, FILES["J8"], intent_sha256=fit.sha(n("J7I", 1)), **({"round": True} if target == "J8" else {}))
    assert reason(fit.authorize(), "stopped") == "stop_unbound"


@pytest.mark.parametrize(("fault", "expected"), [
    ("valid", None), ("absent", "boundary_failed"), ("swapped", "capture_unbound"), ("wrong_bytes", "capture_unbound"),
    ("raw_before_intent", "stop_timing"), ("j8_before_raw", "stop_timing"), ("intent_before_j0", "stop_timing"),
])
def test_every_stop_observation_has_a_bound_capture_in_order(tmp_path, fault, expected):
    fit = Fit(tmp_path)
    fit.live()
    fit.stop()                                                       # J7I_1 at 180, J7R_1 at 190, J8 at 200
    intent, raw = n("J7I", 1), n("J7R", 1)
    collector = fit.work.capture
    if fault == "absent":
        del fit.work.times[raw]
    elif fault in ("swapped", "wrong_bytes"):
        def capture(name, data):
            receipt = collector(name, data)
            if name != raw:
                return receipt
            if fault == "swapped":
                return dataclasses.replace(receipt, name=intent)
            return dataclasses.replace(receipt, sha256=terms.sha256_hex(data + b" "))
        fit.inputs = dataclasses.replace(fit.inputs, capture=capture)
    elif fault == "raw_before_intent":
        fit.work.set(raw, 175)
    elif fault == "j8_before_raw":
        fit.work.set(FILES["J8"], 185)
    elif fault == "intent_before_j0":
        fit.work.set(intent, 0)
    assert reason(fit.authorize(), "stopped") == expected


def test_the_configured_rate_comes_only_from_the_pinned_cloud_configuration(tmp_path):
    assert terms.CLOUD_CONFIG_SHA256 == terms.sha256_hex(CLOUD_RAW)
    configured = terms.pinned_configured_rate(CLOUD_RAW)
    inputs = checked_inputs(Clockwork())
    ctx = fit_context(inputs, evidence_overrides={"rate": {"usd_per_s": "0.0001"}})
    assert ctx.envelope.rate_usd_per_s == configured > Decimal("0.0001")  # the configured rate exceeds the fresh one
    assert ctx.evidence["cloud_config_sha256"] == terms.CLOUD_CONFIG_SHA256
    assert ctx.j0_record()["evidence"]["cloud_config_sha256"] == terms.CLOUD_CONFIG_SHA256
    lower = CLOUD_RAW.replace(b"L40S: 1.95", b"L40S: 0.10")
    assert lower != CLOUD_RAW
    for raw in (lower, CLOUD_RAW + b"\n", b""):
        with refuses("cloud_config_unbound"):
            fit_context(inputs, evidence_overrides={"rate": {"usd_per_s": "0.0001"}}, cloud_raw=raw)


def test_an_unverifiable_j3v_is_a_gap_and_accounting_reads_j3_and_its_frame(tmp_path):
    fit = Fit(tmp_path)
    fit.at_j2()
    fit.stream()
    raw, _ = fit.receive()
    _, _, doc = fit.validate(raw)
    rewrite(fit, FILES["J3V"], frame={**doc["frame"], "header_sha256": "0" * 64})
    assert FILES["J3V"] in fit.scan().survivors
    fit.stop(branch="safety")
    fit.account()                                                    # the frame's own marker is the delivering one
    result = fit.authorize()
    assert reason(result, "publication") == "journal_gap" and not result.granted("outcome")
    assert result.granted("stopped") and result.granted("accounted") and not result.granted("closed")


def test_a_recorded_result_that_is_not_one_placed_j3_withholds_accounting(tmp_path):
    fit = Fit(tmp_path)
    fit.at_j2()
    fit.stream()
    fit.receive()
    rewrite(fit, FILES["J3"], j2_sha256="0" * 64)                     # J3 no longer follows this J2
    assert FILES["J3"] in fit.scan().survivors
    fit.stop(branch="safety")
    fit.account()
    result = fit.authorize()
    assert result.granted("stopped") and reason(result, "accounted") == "delivery_unresolved"


# ---- the 2252 corrections: bounded frame reads (F-H) and the peer N-1 control ----

def test_the_authority_and_its_writers_keep_a_received_frame_only_within_the_checked_f_cap(tmp_path, monkeypatch):
    fit = Fit(tmp_path)
    fit.at_j2()
    fit.stream()
    raw, doc = fit.receive()
    frame_read = ("received/frame.bin", fit.ctx.lifecycle.f_cap, doc["frame_length"])
    calls = frame_reads(monkeypatch)
    verified, j3v_raw, _ = fit.validate(raw)
    assert calls and set(calls) == {frame_read}                       # both scans and validate_received's own read
    calls.clear()
    fit.publish(verified, j3v_raw)
    sizes = {f"outputs/{name}": len((fit.journal / "outputs" / name).read_bytes()) for name in frame.output_names(FIT)}
    published = [call for call in calls if call[0].startswith("outputs/")]
    assert sorted(name for name, _, _ in published) == sorted(sizes)
    assert all(limit == kept == sizes[name] for name, limit, kept in published)  # the re-read of what was written
    assert {call for call in calls if not call[0].startswith("outputs/")} == {frame_read}
    fit.outcome("completed")
    fit.stop()
    fit.account()
    calls.clear()
    result = fit.authorize()
    assert result.granted("outcome") and result.granted("accounted")
    assert {call for call in calls if not call[0].startswith("outputs/")} == {frame_read}
    assert {(limit, kept) for name, limit, kept in calls if name.startswith("outputs/")} == {(None, None)}


def test_a_bad_j3v_keeps_its_marker_census_through_one_bounded_frame_read(tmp_path, monkeypatch):
    fit = Fit(tmp_path)
    fit.at_j2()
    fit.stream()
    raw, j3 = fit.receive()
    _, _, doc = fit.validate(raw)
    rewrite(fit, FILES["J3V"], frame={**doc["frame"], "header_sha256": "0" * 64})
    fit.stop(branch="safety")
    fit.account()
    calls = frame_reads(monkeypatch)
    result = fit.authorize()
    assert reason(result, "publication") == "journal_gap" and result.granted("stopped") and result.granted("accounted")
    assert calls and set(calls) == {("received/frame.bin", fit.ctx.lifecycle.f_cap, j3["frame_length"])}


@pytest.mark.parametrize(("extra", "expected"), [(0, None), (1, "envelope_breach")])
def test_billed_seconds_beyond_x_f_breach_the_envelope_with_money_within_its_bounds(tmp_path, extra, expected):
    """Peer N-1: the F-A time clause itself, called directly with every money item within its bound. Through
    :func:`authorize` the inventory record already refuses more than X_f billed seconds at accounting."""
    fit = Fit(tmp_path)
    core = {"billed_items_usd": {"compute": "0.0336"}, "billed_seconds": str(fit.ctx.lifecycle.x_f_s + extra),
            "actual_total_usd": "0.0336"}
    work = SimpleNamespace(ctx=fit.ctx)
    if expected is None:
        authority._Authorizer.within_envelope(work, core)
    else:
        with refuses(expected):
            authority._Authorizer.within_envelope(work, core)
