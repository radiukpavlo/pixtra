"""Generated controls of the A.2a desk interpreters (:mod:`cxr_audit.cloud.rehearsal_desk`) over the accepted
limited_b core.

Every desk record, pin, read, window, allocation and accounting view here is generated from the limited closure's
fixtures; nothing is a PI decision, a ledger or billing read, a credit balance, a window confirmation, an M-5 approval
or a storage qualification. The accepted predicates run as they are: no control patches one out, and the one spy on
``fit_context`` and ``authorize`` only observes them."""
from __future__ import annotations

import ast
import dataclasses
import json
from pathlib import Path

import pytest
from stream2_rehearsal_fixtures import APP_ID, CLOUD_RAW, RUN, WEIGHTS
from test_stream2_rehearsal_limited import (
    ALLOCATION,
    E_F,
    FIT1,
    FIT2,
    M5,
    LimitedFit,
    Run,
    credit_read,
    first_ready,
    refuses,
    summaries,
)
from test_stream2_rehearsal_orchestration import (
    Desk,
    client,
    closed,
    done,
    held,
    posted,
)

from cxr_audit.cloud import rehearsal_authority as authority
from cxr_audit.cloud import rehearsal_desk as desk
from cxr_audit.cloud import rehearsal_limited as limited
from cxr_audit.cloud import rehearsal_orchestration as orc
from cxr_audit.cloud import rehearsal_terms as terms

H = 585                                                              # the generated fixture's horizon H, in seconds
# The CheckedInputs fields the fixture keeps supplying when the desk supplies its own; every other field is None.
FIXTURE_FIELDS = ("go_ahead", "ledger_row", "accepted_source", "rate", "clock", "capture_log", "admission_pin")


def carrier(schema: str, **fields) -> bytes:
    return terms.canonical_bytes({"schema": schema, "purpose": desk.PURPOSES[schema], **fields}, newline=True)


def window_record(fit: LimitedFit, /, **changes) -> bytes:
    return carrier(desk.WINDOW_SCHEMA, **{**fit.window, **changes})


def allocation_record(run: Run, **changes) -> bytes:
    a = run.allocation
    return carrier(desk.ALLOCATION_SCHEMA, **{"run_id": a.run_id, "allocation_id": a.allocation_id,
                                              "fits": list(a.fits), "m5_sha256": a.m5_sha256, **changes})


def accounting_record(run: Run, **changes) -> bytes:
    t = run.tail
    return carrier(desk.ACCOUNTING_SCHEMA, **{
        "run_id": RUN, "committed_usd": t.committed_usd, "in_flight_usd": t.in_flight_usd,
        "represented_usd": dict(t.represented_usd), "credits_remaining_usd": t.credits_remaining_usd,
        "credit_entry": dict(t.credit_entry), "cash_limit_usd": t.cash_limit_usd, "credits_only": t.credits_only,
        "attested_utc": t.attested_utc, "complete": t.complete, **changes})


def without(raw: bytes, key: str) -> bytes:
    doc = json.loads(raw)
    del doc[key]
    return terms.canonical_bytes(doc, newline=True)


def pinned(raw: bytes) -> desk.DeskRecord:
    return desk.DeskRecord(raw, terms.sha256_hex(raw))


class Source:
    """The generated current suppliers of one run, each derived from the fixture's run state at every call."""

    def __init__(self, run: Run):
        self.run, self.windows, self.calls = run, [], []
        self.allocation_raw = self.accounting_raw = None            # None: the record of the run's state now
        self.faults: set[str] = set()                                # roles whose record no longer matches its pin
        self.window_fault: str | None = None                         # a generated window-pin supplier fault

    def window_pins(self) -> tuple:
        self.calls.append("window")
        pins = tuple(terms.sha256_hex(raw) for raw in self.windows)
        if self.window_fault == "raises":
            raise OSError("generated window pin store unavailable")
        if self.window_fault == "wrong_type":
            return list(pins)
        if self.window_fault == "over_cap":                          # the bound pin among more than eight
            return pins + tuple(f"{n:064x}" for n in range(desk.WINDOW_PINS_MAX))
        if self.window_fault == "removed":                           # the first fit's L1-bound pin rotated out
            return pins[1:]
        return pins

    def _record(self, role: str, raw: bytes) -> desk.DeskRecord:
        return desk.DeskRecord(raw, "0" * 64) if role in self.faults else pinned(raw)

    def allocation(self) -> desk.DeskRecord:
        self.calls.append("allocation")
        return self._record("allocation", self.allocation_raw or allocation_record(self.run))

    def accounting(self) -> desk.DeskRecord:
        self.calls.append("accounting")
        return self._record("accounting", self.accounting_raw or accounting_record(self.run))

    def reads(self, fit: str) -> desk.ReadSet:
        self.calls.append(("reads", fit))
        raws = tuple(self.run.reads[fit])
        if "reads" in self.faults:                                   # pins that no longer pair with the reads
            return desk.ReadSet(raws, ("0" * 64,) * (len(raws) + 1))
        return desk.ReadSet(raws, tuple(terms.sha256_hex(raw) for raw in raws))

    def sources(self, **changes) -> desk.DeskSources:
        values = {"run_id": RUN, "window_pins": self.window_pins, "allocation": self.allocation,
                  "accounting": self.accounting, "reads": self.reads, **changes}
        return desk.DeskSources(**values)


def prior_source(first: LimitedFit, *, admission_raw: bytes | None = None, window_raw: bytes | None = None,
                 inputs=None) -> desk.PriorSource:
    """The first fit's generated ingredients: its layout, the bytes fixed at L1 and its current boundaries."""
    return desk.PriorSource(first.paths, first.at(0), len(WEIGHTS), CLOUD_RAW, first.terms_raw,
                            terms.sha256_hex(first.terms_raw), first.evidence["go_ahead"], first.row(),
                            first.evidence["source"], first.evidence["rate"],
                            admission_raw or first.admission.record, window_raw or first.window_raw(),
                            inputs or (lambda: first.inputs), first.readers)


def damaged(at: int):
    def damage(lines: list[bytes]) -> list[bytes]:
        return [*lines[:at], b'{"schema":"cxr_audit.rehearsal_capture_rec']
    return damage


def never(*_args):
    raise AssertionError("a desk source was called")


# ---- defaults and composition ----

def test_with_no_configured_source_every_field_is_unavailable_and_nothing_is_called():
    fields = [item.name for item in dataclasses.fields(authority.CheckedInputs)]
    assert desk.desk_inputs(None) == authority.CheckedInputs()
    bare = desk.desk_inputs(desk.DeskSources(RUN))
    assert all(getattr(bare, name) is None for name in fields)
    sources = desk.DeskSources(RUN, window_pins=never, allocation=never, accounting=never, reads=never)
    full = desk.desk_inputs(sources)                                 # constructing reads, parses and calls nothing
    assert {name for name in fields if getattr(full, name) is not None} == set(desk.DESK_FIELDS) - {"prior_state"}
    assert desk.desk_status(sources) == {
        "mode": desk.GENERATED_ONLY, "operational": desk.NOT_OPERATIONAL,
        "roles": {name: "unavailable" if name == "prior_state" else "generated" for name in desk.DESK_FIELDS}}
    assert desk.desk_status(None)["roles"] == {name: "unavailable" for name in desk.DESK_FIELDS}
    with refuses("desk_invalid"):
        desk.desk_inputs(object())
    with refuses("desk_invalid"):
        desk.desk_inputs(desk.DeskSources(RUN, allocation="not callable"))
    with refuses("run_invalid"):
        desk.desk_inputs(desk.DeskSources("../x"))


# ---- the window ----

def test_the_window_role_reads_a_pinned_carrier_record_into_the_accepted_window(tmp_path):
    fit = LimitedFit(tmp_path)
    source = Source(fit.run)
    raw = window_record(fit)
    source.windows.append(raw)
    window = desk.desk_inputs(source.sources()).window(raw)
    assert window == limited.PiWindow(**fit.window)
    assert limited.window_check(window, run_id=RUN, fit=FIT1, at_s=fit.now, horizon_s=H)["end_utc"] == fit.at(3600)
    assert source.calls == ["window"]                                # no other role was read for the window


WINDOWS = {"extra": "desk_record_invalid", "missing": "desk_record_invalid", "schema": "desk_record_invalid",
           "purpose": "desk_record_invalid", "noncanonical": "desk_record_invalid", "not_string": "desk_record_invalid",
           "boolean": "desk_record_invalid", "run": "desk_record_unbound", "fit": "desk_record_unbound"}


@pytest.mark.parametrize("case", sorted(WINDOWS))
def test_a_malformed_or_foreign_window_record_refuses_even_when_pinned(tmp_path, case):
    fit = LimitedFit(tmp_path)
    raw = {"extra": lambda: window_record(fit, note="x"), "missing": lambda: without(window_record(fit), "fit"),
           "schema": lambda: terms.canonical_bytes({**json.loads(window_record(fit)), "schema": "other/1"},
                                                   newline=True),
           "purpose": lambda: terms.canonical_bytes({**json.loads(window_record(fit)), "purpose": "PI_FINAL"},
                                                    newline=True),
           "noncanonical": lambda: json.dumps(json.loads(window_record(fit)), indent=1).encode(),
           "not_string": lambda: window_record(fit, end_utc=3600), "boolean": lambda: window_record(fit, fit=True),
           "run": lambda: window_record(fit, run_id="reh-other-1"), "fit": lambda: window_record(fit, fit="resnet99"),
           }[case]()
    with refuses(WINDOWS[case]):
        desk.read_window(raw, run_id=RUN, pins=lambda: (terms.sha256_hex(raw),))


def test_a_window_outside_its_current_pins_or_bounds_refuses_before_it_is_interpreted(tmp_path):
    fit = LimitedFit(tmp_path)
    raw = window_record(fit)
    for pins, reason in (((), "desk_record_unpinned"), ((terms.sha256_hex(raw).upper(),), "desk_source_invalid"),
                         ([terms.sha256_hex(raw)], "desk_source_invalid"),
                         (("0" * 64,) * (desk.WINDOW_PINS_MAX + 1), "desk_source_invalid")):
        with refuses(reason):
            desk.read_window(raw, run_id=RUN, pins=lambda pins=pins: pins)
    with refuses("desk_source_failed"):
        desk.read_window(raw, run_id=RUN, pins=never)
    for bad in (b"", b"x" * (terms.RECORD_MAX + 1), raw.decode()):
        with refuses("desk_record_invalid"):
            desk.read_window(bad, run_id=RUN, pins=never)            # bounded before any pin is even asked for


# ---- the allocation ----

def test_the_allocation_role_reads_the_run_wide_record_and_the_core_decides_its_binding(tmp_path):
    fit = LimitedFit(tmp_path)
    source = Source(fit.run)
    allocation = desk.desk_inputs(source.sources()).allocation()
    assert allocation == limited.Allocation(ALLOCATION, RUN, terms.FITS, M5)
    bound = limited.allocation_check(allocation, run_id=RUN, fit=FIT1, liabilities={}, new_usd=E_F)
    assert (bound["allocation_id"], bound["m5_sha256"]) == (ALLOCATION, M5)
    source.allocation_raw = allocation_record(fit.run, fits=[FIT2, FIT1])           # mixed: shape only, then the core
    with refuses("allocation_unbound"):
        limited.allocation_check(desk.desk_inputs(source.sources()).allocation(), run_id=RUN, fit=FIT1,
                                 liabilities={}, new_usd=E_F)


ALLOCATIONS = {"foreign_run": ({"run_id": "reh-other-1"}, "desk_record_unbound"),
               "fits_text": ({"fits": "resnet50,convnext"}, "desk_record_invalid"),
               "fits_empty": ({"fits": []}, "desk_record_invalid"),
               "fits_numbers": ({"fits": [1, 2]}, "desk_record_invalid"),
               "m5": ({"m5_sha256": "E" * 64}, "desk_record_invalid"),
               "identifier": ({"allocation_id": ""}, "desk_record_invalid"),
               "extra": ({"note": "x"}, "desk_record_invalid")}


@pytest.mark.parametrize("case", sorted(ALLOCATIONS))
def test_a_malformed_or_foreign_allocation_record_refuses(tmp_path, case):
    run = LimitedFit(tmp_path).run
    changes, reason = ALLOCATIONS[case]
    raw = allocation_record(run, **changes)
    with refuses(reason):
        desk.read_allocation(run_id=RUN, supplier=lambda: pinned(raw))


def test_an_allocation_record_off_its_pin_or_of_another_type_refuses(tmp_path):
    raw = allocation_record(LimitedFit(tmp_path).run)
    for supplied, reason in ((desk.DeskRecord(raw, "0" * 64), "desk_record_unpinned"),
                             (desk.DeskRecord(raw, terms.sha256_hex(raw).upper()), "desk_record_invalid"),
                             (desk.DeskRecord(raw.decode(), terms.sha256_hex(raw)), "desk_record_invalid"),
                             (raw, "desk_source_invalid")):
        with refuses(reason):
            desk.read_allocation(run_id=RUN, supplier=lambda supplied=supplied: supplied)
    with refuses("desk_source_failed"):
        desk.read_allocation(run_id=RUN, supplier=never)


# ---- the accounting view ----

def test_the_accounting_role_copies_the_view_and_the_core_decides_completeness_and_the_attestation(tmp_path):
    fit = LimitedFit(tmp_path)
    source = Source(fit.run)
    accounting = desk.desk_inputs(source.sources()).accounting
    tail = accounting()
    assert limited.tail_record(tail) == limited.tail_record(fit.run.tail)
    assert limited.cash_attestation(tail, at_s=fit.now) == limited.cash_attestation(fit.run.tail, at_s=fit.now)
    with pytest.raises(TypeError):
        tail.represented_usd[FIT1] = "0.2000"                        # the returned view is read-only
    fit.run.tail = dataclasses.replace(fit.run.tail, committed_usd="0.5000", represented_usd={FIT1: "0.2000"})
    later = accounting()                                             # the current view, never a cached one
    assert (later.committed_usd, dict(later.represented_usd)) == ("0.5000", {FIT1: "0.2000"})
    assert (tail.committed_usd, dict(tail.represented_usd)) == ("0.0310", {})                 # the earlier one stays
    source.accounting_raw = accounting_record(fit.run, complete=False)
    with refuses("accounting_incomplete"):
        limited.tail_record(accounting())                            # false stays false; the core refuses it
    source.accounting_raw = accounting_record(fit.run, credits_only=False)
    with refuses("cash_limit_unattested"):
        limited.cash_attestation(accounting(), at_s=fit.now)


ACCOUNTS = {"complete_text": {"complete": "true"}, "complete_number": {"complete": 1},
            "credits_only_text": {"credits_only": "yes"}, "foreign_fit": {"represented_usd": {"resnet99": "0.1"}},
            "exponent": {"represented_usd": {FIT1: "1e3"}}, "negative": {"committed_usd": "-1"},
            "missing_total": {"credits_remaining_usd": None}, "credit_entry": {"credit_entry": {"path": "x.md"}},
            "attested": {"attested_utc": "yesterday"}, "extra": {"note": "x"}}


@pytest.mark.parametrize("case", sorted(ACCOUNTS))
def test_a_malformed_accounting_record_refuses_and_nothing_is_filled_in(tmp_path, case):
    raw = accounting_record(LimitedFit(tmp_path).run, **ACCOUNTS[case])
    with refuses("desk_record_invalid"):
        desk.read_accounting(run_id=RUN, supplier=lambda: pinned(raw))


def test_an_accounting_record_of_another_run_or_without_a_field_refuses(tmp_path):
    run = LimitedFit(tmp_path).run
    for raw, reason in ((accounting_record(run, run_id="reh-other-1"), "desk_record_unbound"),
                        (without(accounting_record(run), "complete"), "desk_record_invalid"),
                        (without(accounting_record(run), "attested_utc"), "desk_record_invalid")):
        with refuses(reason):
            desk.read_accounting(run_id=RUN, supplier=lambda raw=raw: pinned(raw))


# ---- the read set ----

def test_the_read_roles_give_the_complete_current_set_in_index_order(tmp_path):
    fit = first_ready(tmp_path)                                      # the closing read and the fresh credit read
    fit.read("0.198933", read=1020, recorded=1030)                   # a later supplemental read is kept too
    source = Source(fit.run)
    inputs = desk.desk_inputs(source.sources())
    raws, pins = inputs.pi_reads(RUN, FIT1), inputs.read_pins(RUN, FIT1)
    assert raws == tuple(fit.run.reads[FIT1]) and len(raws) == 3
    reads = limited.read_pi_reads(raws, pins, run_id=RUN, fit=FIT1, app_id=APP_ID)
    assert [read.purpose for read in reads] == [limited.CLOSING, limited.PRE_FIT2_CREDIT, limited.SUPPLEMENTAL]
    assert source.calls == [("reads", FIT1)] * 2                     # one supplier call per boundary call
    assert inputs.pi_reads(RUN, FIT2) == ()


def test_a_read_set_that_changes_between_the_raw_and_pin_lookups_is_refused_by_the_core(tmp_path):
    fit = first_ready(tmp_path)
    generations = [tuple(fit.run.reads[FIT1])]
    fit.read("0.198933", read=1020, recorded=1030)
    generations.append(tuple(fit.run.reads[FIT1]))

    def shifting(_fit: str) -> desk.ReadSet:
        raws = generations.pop(0)
        return desk.ReadSet(raws, tuple(terms.sha256_hex(raw) for raw in raws))
    inputs = desk.desk_inputs(desk.DeskSources(RUN, reads=shifting))
    raws, pins = inputs.pi_reads(RUN, FIT1), inputs.read_pins(RUN, FIT1)
    assert (len(raws), len(pins)) == (2, 3)                          # nothing retried, dropped or renumbered
    with refuses("cost_read_unpinned"):
        limited.read_pi_reads(raws, pins, run_id=RUN, fit=FIT1, app_id=APP_ID)


def test_a_read_set_off_its_pins_out_of_bounds_or_of_another_run_or_fit_refuses(tmp_path):
    fit = first_ready(tmp_path)
    raws = tuple(fit.run.reads[FIT1])
    good = tuple(terms.sha256_hex(raw) for raw in raws)
    cases = ((desk.ReadSet(raws, tuple(reversed(good))), "desk_record_unpinned"),
             (desk.ReadSet(raws, good[:1]), "desk_source_invalid"),
             (desk.ReadSet(list(raws), list(good)), "desk_source_invalid"),
             (desk.ReadSet(raws[:1] * (limited.READS_MAX + 1), good[:1] * (limited.READS_MAX + 1)),
              "desk_source_invalid"),
             (desk.ReadSet((b"x" * (limited.READ_RECORD_MAX + 1),), ("0" * 64,)), "desk_record_invalid"),
             ((raws, good), "desk_source_invalid"))
    for supplied, reason in cases:
        with refuses(reason):
            desk.read_set(RUN, FIT1, desk_run=RUN, supplier=lambda _fit, supplied=supplied: supplied)
    for run_id, other in (("reh-other-1", FIT1), (RUN, "resnet99")):
        with refuses("desk_record_unbound"):
            desk.read_set(run_id, other, desk_run=RUN, supplier=never)


# ---- the prior: a fresh authority on every lookup ----

def test_every_prior_lookup_rebuilds_the_context_and_authorizes_the_current_first_fit(tmp_path, monkeypatch):
    first = first_ready(tmp_path)
    seen, accepted_context, accepted_authorize = [], desk.fit_context, desk.authorize

    def context(**values):
        seen.append(("fit_context", values["admission_raw"] == first.admission.record))
        return accepted_context(**values)

    def authorized(*args, **values):
        seen.append("authorize")
        return accepted_authorize(*args, **values)
    monkeypatch.setattr(desk, "fit_context", context)
    monkeypatch.setattr(desk, "authorize", authorized)
    prior_state = desk.desk_inputs(desk.DeskSources(RUN, prior=prior_source(first))).prior_state
    before, again = prior_state(RUN, FIT1), prior_state(RUN, FIT1)
    assert seen == [("fit_context", True), "authorize"] * 2 and before is not again
    assert before.limited == again.limited == first.authorize().limited
    first.read("0.198933", read=1020, recorded=1030)                 # a later read, not yet recorded
    now = prior_state(RUN, FIT1)
    assert (before.limited["pending"], now.limited["pending"]) == (0, 1)       # current, never cached
    for run_id, fit in ((RUN, FIT2), ("reh-other-1", FIT1)):
        with refuses("prior_request_invalid"):
            prior_state(run_id, fit)


def test_a_nested_prior_lookup_refuses_and_the_boundary_stays_usable(tmp_path):
    first = first_ready(tmp_path)
    boundary, nested = [], []

    def inputs() -> authority.CheckedInputs:
        try:
            boundary[0](RUN, FIT1)
        except terms.RehearsalRefusal as exc:
            nested.append(exc.reason)
        return first.inputs
    boundary.append(desk.desk_inputs(desk.DeskSources(RUN, prior=prior_source(first, inputs=inputs))).prior_state)
    assert type(boundary[0](RUN, FIT1)) is authority.Authority and nested == ["prior_recursive"]
    assert type(boundary[0](RUN, FIT1)) is authority.Authority and nested == ["prior_recursive"] * 2


PRIOR = {"none": None, "read": "prior_fit_held", "breach": "prior_fit_contradicted", "damage": "capture_tail_held"}
# What the desk lookup itself shows on the changed first fit, before the core refuses it.
SHOWN = {"none": ("pending", 0), "read": ("pending", 1), "breach": ("contradiction", "envelope_breach")}


@pytest.mark.parametrize("later", sorted(PRIOR))
def test_the_second_fits_preflight_holds_on_the_first_fits_state_derived_through_the_desk(tmp_path, monkeypatch,
                                                                                          later):
    first = first_ready(tmp_path)
    second = LimitedFit(tmp_path, FIT2, t0_offset=1500, run=first.run)
    seen, accepted_context, accepted_authorize = [], desk.fit_context, desk.authorize

    def context(**values):                                           # observes, then forwards unchanged
        seen.append(("fit_context", values["admission_raw"] == first.admission.record,
                     values["inputs"] is first.inputs))
        return accepted_context(**values)

    def authorized(paths, **values):
        seen.append(("authorize", paths == first.paths))
        return accepted_authorize(paths, **values)
    monkeypatch.setattr(desk, "fit_context", context)
    monkeypatch.setattr(desk, "authorize", authorized)
    prior_state = desk.desk_inputs(desk.DeskSources(RUN, prior=prior_source(first))).prior_state
    second.inputs = dataclasses.replace(second.inputs, prior_state=prior_state)
    if later == "read":
        first.read("0.198933", read=1020, recorded=1030)
    elif later == "breach":
        first.read("0.300000", read=1070, recorded=1080)             # above E_f and recorded: a confirmed breach
        first.post(now=1100, capture=1110)
    elif later == "damage":
        first.damage = damaged(len(first.captured))
    lookup = [("fit_context", True, True), ("authorize", True)]
    current = prior_state(RUN, FIT1)                                 # R-1: the changed state, derived by the desk
    assert seen == lookup and type(current) is authority.Authority
    state = current.limited
    if later == "damage":
        assert state["capture_fault"] is not None
    else:
        key, value = SHOWN[later]
        assert state[key] == value
    if PRIOR[later] is None:
        admission = second.preflight(prior=current)
        assert json.loads(admission.record)["limited"]["prior"] == limited.prior_binding(state)
        assert seen == lookup * 2                                    # the core derived it once more through the desk
    else:
        with refuses(PRIOR[later]):
            second.preflight(prior=current)                          # the core refuses the desk-derived state
        assert seen == lookup                                        # before any second lookup


# ---- the two-fit flow on the desk fields ----

def compose(fit: LimitedFit, inputs: authority.CheckedInputs) -> None:
    """The desk supplies exactly its fields; the fixture keeps FIXTURE_FIELDS; every other field stays None."""
    fit.inputs = dataclasses.replace(fit.inputs, **{name: getattr(inputs, name) for name in desk.DESK_FIELDS})
    kept = {item.name for item in dataclasses.fields(authority.CheckedInputs) if getattr(fit.inputs, item.name)}
    assert kept == (set(FIXTURE_FIELDS) | set(desk.DESK_FIELDS)) - ({"prior_state"} if inputs.prior_state is None
                                                                       else set())


def desk_evidence(fit: LimitedFit) -> orc.FitEvidence:
    return orc.FitEvidence(fit.fit, fit.at(0), len(WEIGHTS), fit.terms_raw, terms.sha256_hex(fit.terms_raw),
                           fit.evidence["go_ahead"], fit.evidence["source"], fit.evidence["rate"], window_record(fit))


def through_submission(orch: orc.Orchestration, fit: LimitedFit) -> None:
    store = orc.FitStore(fit.paths, fit.own, fit.inputs, fit.readers)
    done(orch.begin(desk_evidence(fit), store))
    for action in (orch.persist, orch.reserve, orch.bind):
        done(action(fit.fit))
    fit.ctx = orch.context(fit.fit)
    done(orch.place_j0(fit.fit))
    fit.clock(5)
    done(orch.submit(fit.fit))


def desk_run(tmp_path) -> tuple[LimitedFit, Source, Desk, orc.Orchestration]:
    first, effects = LimitedFit(tmp_path), Desk()
    source = Source(first.run)
    source.windows.append(window_record(first))
    compose(first, desk.desk_inputs(source.sources()))
    effects.fits[FIT1] = first
    return first, source, effects, orc.Orchestration(run_id=RUN, cloud_raw=CLOUD_RAW, effects=effects.effects())


def test_the_ordered_two_fit_flow_runs_on_the_desk_fields_and_the_accepted_core(tmp_path):
    first, source, effects, orch = desk_run(tmp_path)
    through_submission(orch, first)
    client(first)
    done(orch.stop(FIT1))
    first.read("0.198933")
    closed(orch, first)
    credit_read(first)
    posted(orch, first, 1, now=1000, capture=1010)
    second = LimitedFit(tmp_path, FIT2, t0_offset=1500, run=first.run)
    source.windows.append(window_record(second))
    effects.fits[FIT2] = second
    prior = prior_source(first, admission_raw=effects.stored[orch.report(FIT1)["admission_sha256"]],
                         window_raw=window_record(first))
    compose(second, desk.desk_inputs(source.sources(prior=prior)))
    through_submission(orch, second)
    client(second)
    done(orch.stop(FIT2))
    second.read("0.150000")
    closed(orch, second)
    decision = orch.completion()
    expected = limited.completion_record(run_id=RUN, allocation_id=ALLOCATION, m5_sha256=M5,
                                         summaries=summaries(first, second))
    assert (decision["status"], decision["record"]) == (orc.DONE, expected)
    assert {"window", "allocation", "accounting", ("reads", FIT1), ("reads", FIT2)} <= set(source.calls)


def test_a_failing_financial_role_withholds_no_proved_stop_and_no_other_role(tmp_path):
    first, source, effects, orch = desk_run(tmp_path)
    through_submission(orch, first)
    client(first)
    source.faults |= {"allocation", "accounting", "reads"}           # all three off their pins (N-1: reads too)
    assert first.inputs.window(window_record(first)) == limited.PiWindow(**first.window)      # still interpreted
    with refuses("desk_record_unpinned"):
        first.inputs.accounting()
    with refuses("desk_source_invalid"):
        first.inputs.pi_reads(RUN, FIT1)
    done(orch.stop(FIT1))                                            # the stop-only route proves the stop
    [intent] = effects.stops()
    assert (intent.scope, intent.branch, intent.app_id) == ("stop_only", "after_outcome", APP_ID)
    first.read("0.198933")
    first.clock(700)
    held(orch.close(FIT1), "boundary_failed")                        # stop-only grants no closure
    assert not (first.journal / authority.FILES["J12L"]).exists()


WINDOW_FAULTS = ("over_cap", "raises", "removed", "wrong_type")


@pytest.mark.parametrize("fault", WINDOW_FAULTS)
def test_a_window_pin_fault_after_j0_withholds_the_stop_with_no_effect(tmp_path, fault):
    """R-2, accepted by integrator ruling 1145 as a disclosed generated limitation: the stop-only route reads the window
    boundary too, so a window-pin supplier fault after J0 withholds the stop in both scopes. HELD ``boundary_failed``:
    no intent, effect or round, never a guessed or unchecked stop."""
    first, source, effects, orch = desk_run(tmp_path)
    through_submission(orch, first)
    client(first)                                                    # J0 captured, identity and outcome ready
    assert (first.journal / authority.FILES["J2"]).exists() and (first.journal / authority.FILES["J6"]).exists()
    source.window_fault = fault                                      # only the window-pin supplier changes
    held(orch.stop(FIT1), "boundary_failed")                         # not not_stoppable or identity_absent
    report = orch.report(FIT1)
    assert effects.stops() == [] and report["phase"] == "submitted"
    assert (report["stop_rounds"], report["stop_intents"], report["stop_polls"]) == (0, [], {"boundary_failed": 1})
    source.window_fault = None                                       # the supplier healthy again: the stop proceeds
    done(orch.stop(FIT1))
    assert [intent.round for intent in effects.stops()] == [1]


# ---- the absent routes ----

ALLOWED_IMPORTS = {"__future__", "re", "collections.abc", "dataclasses", "types", "typing",
                   "cxr_audit.cloud.rehearsal_authority", "cxr_audit.cloud.rehearsal_limited",
                   "cxr_audit.cloud.rehearsal_store", "cxr_audit.cloud.rehearsal_terms"}


@pytest.mark.parametrize("mode", ["rehearse", "reconcile"])
def test_no_path_root_route_clock_or_provider_code_exists_and_the_cli_still_refuses(capsys, mode):
    from cxr_audit import cli

    tree = ast.parse(Path(desk.__file__).read_text(encoding="utf-8"))
    names = {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    names |= {node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    assert names <= ALLOWED_IMPORTS
    called = {node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", "")
              for node in ast.walk(tree) if isinstance(node, ast.Call)}
    assert not called & {"open", "listdir", "scandir", "walk", "glob", "iterdir", "read_bytes", "read_text",
                         "write_bytes", "write_text", "getenv", "stat", "lstat", "exists", "is_dir", "resolve",
                         "sleep", "time", "Popen", "system", "run", "urlopen", "exec", "eval"}
    attributes = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    assert not attributes & {"environ", "argv"}
    assert not any(isinstance(node, (ast.While, ast.AsyncFunctionDef, ast.Await)) for node in ast.walk(tree))
    assert "rehearsal_desk" not in Path(cli.__file__).read_text(encoding="utf-8")
    assert cli.main(["rehearsal", "--mode", mode, "--fit", FIT1]) == cli.EXIT_REFUSED
    assert capsys.readouterr().err == "rehearsal refused: cloud_route_disabled\n"
