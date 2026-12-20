"""Generated controls of the increment 2b orchestration (:mod:`cxr_audit.cloud.rehearsal_orchestration`) over the
accepted limited_b core.

Every term, record, read, window, attestation, allocation, accounting view, reservation, receipt, clock and adapter here
is generated, built on the limited closure's generated fixtures; nothing is a provider statement, a PI decision, a bill,
a credit balance, a window confirmation, a storage qualification or an approval. The accepted predicates run as they
are: no control patches one out to make a positive path pass, and the two that wrap ``limited_preflight`` and
``ceiling_check`` only observe them or force a refusal."""
from __future__ import annotations

import ast
import dataclasses
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from stream2_rehearsal_fixtures import APP_ID, CLOUD_RAW, RUN, WEIGHTS, generated
from test_stream2_rehearsal_limited import (
    ALLOCATION,
    E_F,
    FIT1,
    FIT2,
    M5,
    LimitedFit,
    Run,
    credit_read,
    summaries,
)

from cxr_audit.cloud import rehearsal_authority as authority
from cxr_audit.cloud import rehearsal_frame as frame
from cxr_audit.cloud import rehearsal_journal as journal
from cxr_audit.cloud import rehearsal_limited as limited
from cxr_audit.cloud import rehearsal_orchestration as orc
from cxr_audit.cloud import rehearsal_store as store
from cxr_audit.cloud import rehearsal_terms as terms

FILES = journal.FILES
OTHER_CREDIT = {"path": "requests/20261025-1831_PI_credit_entry_GENERATED.md", "sha256": "c" * 64}


def leaked(*_args):
    raise OSError("generated private adapter text 7f3a")


class Desk:
    """The generated adapters of one run. Durable admission storage is modelled in memory (never storage
    qualification), L1 is the limited fixture's modelled reservation, J0 and the stop records go through the fixture's
    exclusive writer and generated collector, and a submission is only recorded."""

    def __init__(self):
        self.fits: dict[str, LimitedFit] = {}
        self.stored: dict[str, bytes] = {}
        self.calls: list[tuple] = []
        self.stop_state = "stopped"
        self.prove = True                    # the generated collector places J8 when the observation shows a stop

    def persist(self, raw: bytes) -> orc.Durability:
        sha = terms.sha256_hex(raw)
        self.stored[sha] = raw
        self.calls.append(("persist", sha))
        return orc.Durability(sha, orc.GENERATED_DURABILITY)

    def append(self, intent: orc.L1Intent) -> bytes:
        fit = self.fits[intent.fit]
        self.calls.append(("l1", intent.fit, intent.admission_sha256))
        held = SimpleNamespace(sha256=intent.admission_sha256, record=self.stored[intent.admission_sha256])
        fit.run.reserve(intent.fit, fit.row(), held)
        return fit.row()

    def place(self, intent: orc.J0Intent) -> None:
        self.calls.append(("j0", intent.fit))
        self.fits[intent.fit].put(intent.name, intent.raw, 1)

    def submit(self, intent: orc.SubmissionIntent) -> None:
        self.calls.append(("submit", intent.fit, intent.submit_s))

    def stop(self, intent: orc.StopIntent) -> None:
        """One generated stop round: its intent, the raw observation and, when it shows the App stopped, J8."""
        self.calls.append(("stop", intent))
        fit, n = self.fits[intent.fit], intent.round
        base = 180 + 40 * (n - 1)
        fit.record("J7I", journal.numbered_name("J7I", n), base, round=n, app_id=intent.app_id,
                   identity_sha256=intent.identity_sha256, branch=intent.branch, outcome_sha256=intent.outcome_sha256)
        fit.put(journal.numbered_name("J7R", n), generated({"app_id": intent.app_id, "state": self.stop_state}),
                base + 10)
        if self.stop_state == "stopped" and self.prove and not (fit.journal / FILES["J8"]).exists():
            fit.record("J8", FILES["J8"], base + 20, round=n, intent_sha256=fit.sha(journal.numbered_name("J7I", n)),
                       raw_sha256=fit.sha(journal.numbered_name("J7R", n)), app_id=intent.app_id,
                       identity_sha256=intent.identity_sha256)
        fit.now = max(fit.now, fit.t0_s + base + 70)               # the generated clock only moves forward here

    def effects(self, **changes) -> orc.Effects:
        values = {"persist_admission": self.persist, "append_l1": self.append, "place_j0": self.place,
                  "submit": self.submit, "stop": self.stop, **changes}
        return orc.Effects(**values)

    def kinds(self) -> list[str]:
        return [call[0] for call in self.calls]

    def stops(self) -> list[orc.StopIntent]:
        return [call[1] for call in self.calls if call[0] == "stop"]


def evidence_of(fit: LimitedFit) -> orc.FitEvidence:
    return orc.FitEvidence(fit.fit, fit.at(0), len(WEIGHTS), fit.terms_raw, terms.sha256_hex(fit.terms_raw),
                           fit.evidence["go_ahead"], fit.evidence["source"], fit.evidence["rate"], fit.window_raw())


def store_of(fit: LimitedFit, **changes) -> orc.FitStore:
    values = {"paths": fit.paths, "own": fit.own, "inputs": fit.inputs, "readers": fit.readers, **changes}
    return orc.FitStore(**values)


def orchestrated(tmp_path, **effects) -> tuple[LimitedFit, Desk, orc.Orchestration]:
    fit, desk = LimitedFit(tmp_path), Desk()
    desk.fits[FIT1] = fit
    return fit, desk, orc.Orchestration(run_id=RUN, cloud_raw=CLOUD_RAW, effects=desk.effects(**effects))


def done(step: orc.Step) -> orc.Step:
    assert (step.status, step.reason, step.mode) == (orc.DONE, None, orc.GENERATED_ONLY), step
    return step


def held(step: orc.Step, reason: str) -> None:
    assert (step.status, step.reason, step.mode) == (orc.HELD, reason, orc.GENERATED_ONLY), step


def refused(step: orc.Step, reason: str) -> None:
    assert (step.status, step.reason, step.mode) == (orc.REFUSED, reason, orc.GENERATED_ONLY), step


def admitted(orch: orc.Orchestration, fit: LimitedFit) -> None:
    """Begin, persist, reserve and bind one fit; the generated client and collector then use its context."""
    done(orch.begin(evidence_of(fit), store_of(fit)))
    done(orch.persist(fit.fit))
    done(orch.reserve(fit.fit))
    done(orch.bind(fit.fit))
    fit.ctx = orch.context(fit.fit)


def submitted(orch: orc.Orchestration, fit: LimitedFit) -> None:
    admitted(orch, fit)
    done(orch.place_j0(fit.fit))
    fit.clock(5)
    done(orch.submit(fit.fit))


def client(fit: LimitedFit, *, j2: bool = True) -> None:
    """The generated client after the submission: J2 (unless already placed), a stream and the published weight frame
    (the limited fixture's live path after J0)."""
    fit.clock(150)
    if j2:
        identity(fit)
    line = frame.marker_line(fit.marker())
    fit.put(journal.numbered_name("STREAM", 1), f"noise\n{line}\n".encode())
    weight_frame = frame.weight_frame(run_id=RUN, fit=fit.fit, marker=fit.marker(), weights=WEIGHTS,
                                      f_cap=fit.ctx.lifecycle.f_cap)
    j3_raw, _ = authority.record_received(fit.paths, received=weight_frame, **fit.kw())
    verified, j3v_raw, _ = authority.validate_received(fit.paths, j3_raw=j3_raw, **fit.kw())
    authority.publish(fit.paths, verified=verified, j3v_raw=j3v_raw, **fit.kw())
    authority.write_outcome(fit.paths, outcome="completed", by="client", **fit.kw())


def identity(fit: LimitedFit) -> None:
    fit.record("J2", FILES["J2"], j0_sha256=fit.sha(FILES["J0"]), app_name=fit.app_name, app_id=APP_ID)


def closed(orch: orc.Orchestration, fit: LimitedFit, *, now: int = 700, capture: int = 710) -> None:
    fit.clock(now)
    done(orch.close(fit.fit))
    fit.captured.append((FILES["J12L"], fit.raw(FILES["J12L"]), fit.t0_s + capture))
    fit.clock(max(now, capture) + 50)


def posted(orch: orc.Orchestration, fit: LimitedFit, n: int, *, now: int, capture: int) -> None:
    fit.clock(now)
    done(orch.post_closure(fit.fit))
    name = journal.numbered_name("PCC", n)
    fit.captured.append((name, fit.raw(name), fit.t0_s + capture))
    fit.clock(max(now, capture) + 50)


def first_through(orch: orc.Orchestration, fit: LimitedFit, *, credit: bool = True) -> None:
    """Fit 1 through the orchestration: closed on its first read, then (optionally) its fresh credit-bound read."""
    submitted(orch, fit)
    client(fit)
    done(orch.stop(fit.fit))
    fit.read("0.198933")
    closed(orch, fit)
    if credit:
        credit_read(fit)
        posted(orch, fit, 1, now=1000, capture=1010)


def second_of(tmp_path, desk: Desk, first: LimitedFit, *, run: Run | None = None) -> LimitedFit:
    second = LimitedFit(tmp_path, FIT2, t0_offset=1500, run=run or first.run)
    desk.fits[FIT2] = second
    return second


def damaged(at: int):
    """A generated capture log cut by a partial line after the first ``at`` receipts; nothing after it is read."""
    def damage(lines: list[bytes]) -> list[bytes]:
        return [*lines[:at], b'{"schema":"cxr_audit.rehearsal_capture_rec']
    return damage


def kept(run: Run) -> tuple:
    return dict(run.pins), dict(run.reservations), run.tail, {fit: list(raws) for fit, raws in run.reads.items()}


# ---- the ordered two-fit flow ----

def test_the_ordered_two_fit_flow_runs_on_the_accepted_core_and_stays_generated(tmp_path):
    first, desk, orch = orchestrated(tmp_path)
    first_through(orch, first)
    second = second_of(tmp_path, desk, first)
    submitted(orch, second)
    client(second)
    done(orch.stop(FIT2))
    second.read("0.150000")
    closed(orch, second)
    assert desk.kinds() == ["persist", "l1", "j0", "submit", "stop"] * 2
    assert ("submit", FIT1, first.t0_s + 5) in desk.calls and ("submit", FIT2, second.t0_s + 5) in desk.calls
    for fit in (first, second):
        report = orch.report(fit.fit)
        assert (report["mode"], report["operational"], report["phase"], report["reason"]) == (
            orc.GENERATED_ONLY, orc.NOT_OPERATIONAL, "closed", None)
        assert (report["l1_attempts"], report["j0_placements"], report["submissions"], report["stop_rounds"],
                report["stop_scope"], report["durability"]) == (1, 1, 1, 1, "full", orc.GENERATED_DURABILITY)
        assert fit.run.pins[fit.row()] == report["admission_sha256"]          # the reservation pins the admission
        assert all(status == orc.DONE for _, status, _ in report["actions"])
    [intent] = [stop for stop in desk.stops() if stop.fit == FIT1]
    assert (intent.round, intent.app_id, intent.branch, intent.scope) == (1, APP_ID, "after_outcome", "full")
    assert (intent.identity_sha256, intent.outcome_sha256) == (first.sha(FILES["J2"]), first.sha(FILES["J6"]))
    decision = orch.completion()
    expected = limited.completion_record(run_id=RUN, allocation_id=ALLOCATION, m5_sha256=M5,
                                         summaries=summaries(first, second))
    assert (decision["mode"], decision["operational"], decision["status"], decision["written"]) == (
        orc.GENERATED_ONLY, orc.NOT_OPERATIONAL, orc.DONE, False)
    assert decision["record"] == expected and expected["study_wave_go_ahead"] is False
    check = orch.completion_check(terms.canonical_bytes(expected, newline=True))
    assert check["status"] == orc.DONE and check["record"] == {"run_liability_usd": expected["run_liability_usd"]}


# ---- before L1: the preflight, the ceiling and the durable admission ----

def test_nothing_reaches_l1_before_the_preflight_and_a_durable_admission(tmp_path):
    fit, desk, orch = orchestrated(tmp_path)
    assert orch.reserve(FIT1) == orc.Step(FIT1, "reserve", orc.REFUSED, "fit_not_begun", "not_started")
    fit.window["confirmed_utc"] = fit.at(-60)                          # confirmed after the preflight's time
    refused(orch.begin(evidence_of(fit), store_of(fit)), "window_not_confirmed")
    for action, reason in ((orch.persist, "admission_absent"), (orch.reserve, "admission_not_durable"),
                           (orch.bind, "not_reserved"), (orch.place_j0, "unbound"), (orch.submit, "j0_absent"),
                           (orch.stop, "not_stoppable"), (orch.close, "stop_unproved")):
        refused(action(FIT1), reason)
    assert desk.calls == [] and orch.report(FIT1)["admission_sha256"] is None
    fit.window["confirmed_utc"] = fit.at(-900)                         # genuinely resolved: a fresh preflight
    done(orch.begin(evidence_of(fit), store_of(fit)))
    refused(orch.reserve(FIT1), "admission_not_durable")              # an early L1 without the durable record
    assert desk.calls == []
    done(orch.persist(FIT1))
    done(orch.reserve(FIT1))
    assert desk.kinds() == ["persist", "l1"] and orch.report(FIT1)["l1_attempts"] == 1


def test_the_ceiling_runs_on_the_admitted_envelope_after_the_preflight_and_before_l1(tmp_path, monkeypatch):
    seen, desks = [], []
    accepted_preflight, accepted_ceiling = orc.limited_preflight, orc.ceiling_check

    def preflight(**values):
        seen.append(("preflight", desks[-1].kinds()))                # the effects of the fit in use so far
        return accepted_preflight(**values)

    def ceiling(**values):
        seen.append(("ceiling", values["new_envelope"].total_usd, list(values["closed_actual_usd"]),
                     list(values["total_bytes"])))
        return accepted_ceiling(**values)
    monkeypatch.setattr(orc, "limited_preflight", preflight)
    monkeypatch.setattr(orc, "ceiling_check", ceiling)
    fit, desk, orch = orchestrated(tmp_path)
    desks.append(desk)
    done(orch.begin(evidence_of(fit), store_of(fit)))
    assert seen == [("preflight", []), ("ceiling", E_F, [], [])] and desk.calls == []
    done(orch.persist(FIT1))
    done(orch.reserve(FIT1))                                         # R2B-1: both again, immediately before the append
    assert seen[2:] == [("preflight", ["persist"]), ("ceiling", E_F, [], [])] and desk.kinds() == ["persist", "l1"]
    seen.clear()

    def over(**_values):
        seen.append("over")
        raise terms.RehearsalRefusal("usd_ceiling", "generated refusal")
    monkeypatch.setattr(orc, "ceiling_check", over)
    other, other_desk, again = orchestrated(tmp_path / "over")       # C2B-1: a fresh generated fit, never reserved
    desks.append(other_desk)
    refused(again.begin(evidence_of(other), store_of(other)), "usd_ceiling")
    assert seen == [("preflight", []), "over"]                       # the preflight passed; the forced ceiling refused
    report = again.report(FIT1)
    assert (report["phase"], report["admission_sha256"], report["l1_attempts"]) == ("not_started", None, 0)
    refused(again.persist(FIT1), "admission_absent")
    assert other_desk.calls == [] and other.row() not in other.run.pins and FIT1 not in other.run.tail.represented_usd
    assert desk.kinds() == ["persist", "l1"]                         # the first run's reservation is left as it was


def test_the_second_fits_ceiling_carries_the_first_fits_liability_and_the_byte_bound(tmp_path, monkeypatch):
    first, desk, orch = orchestrated(tmp_path)
    first_through(orch, first)
    second = second_of(tmp_path, desk, first)
    seen, accepted = [], orc.ceiling_check

    def ceiling(**values):
        seen.append((values["new_envelope"].total_usd, list(values["closed_actual_usd"]),
                     list(values["unclosed_envelope_usd"]), list(values["total_bytes"])))
        return accepted(**values)
    monkeypatch.setattr(orc, "ceiling_check", ceiling)
    done(orch.begin(evidence_of(second), store_of(second)))
    done(orch.persist(FIT2))
    done(orch.reserve(FIT2))
    record = json.loads(desk.stored[orch.report(FIT2)["admission_sha256"]])
    liability = first.authorize().limited["liability_usd"]          # L_1, an upper bound, never the actual charge
    assert record["limited"]["prior"]["liability_usd"] == liability
    expected = (terms.decimal_term(record["envelope_total_usd"], "envelope"), [terms.decimal_term(liability, "l1")],
                [], [terms.PER_FIT_BYTES])
    assert seen == [expected, expected]                              # at begin and again immediately before L1


def _fresh(fit: LimitedFit, change: str) -> None:
    """A generated change between the durable admission and the L1 attempt."""
    run = fit.run
    if change == "budget":
        run.tail = dataclasses.replace(run.tail, credits_remaining_usd="0.00")
    elif change == "attestation":
        run.tail = dataclasses.replace(run.tail, attested_utc=fit.at(-7321))    # 7201 s old at the preflight's time
    elif change == "window":
        fit.clock(3100)                                              # now + H lies after the window's end
    elif change == "allocation_m5":
        run.allocation = dataclasses.replace(run.allocation, m5_sha256="f" * 64)
    elif change == "balance":
        run.tail = dataclasses.replace(run.tail, credits_remaining_usd="99.00")


FRESH = {"budget": "budget_guard", "attestation": "cash_limit_unattested", "window": "window_too_short",
         "allocation_m5": "admission_basis_changed", "balance": "admission_basis_changed"}


@pytest.mark.parametrize("change", sorted(FRESH))
def test_a_change_before_the_append_refuses_l1_without_consuming_it(tmp_path, change):
    fit, desk, orch = orchestrated(tmp_path)
    done(orch.begin(evidence_of(fit), store_of(fit)))
    done(orch.persist(FIT1))
    run = fit.run
    pins, allocation, tail, now = kept(run), run.allocation, run.tail, fit.now
    _fresh(fit, change)
    refused(orch.reserve(FIT1), FRESH[change])                       # REFUSED: the one attempt is not consumed
    report = orch.report(FIT1)
    assert report["l1_attempts"] == 0 and desk.kinds() == ["persist"] and fit.row() not in fit.run.pins
    changed = FRESH[change] == "admission_basis_changed"
    assert (report["phase"], report["admission_sha256"] is None) == (("not_started", True) if changed
                                                                     else ("durable", False))
    run.allocation, run.tail, fit.now = allocation, tail, now        # C2B-2: genuinely resolved; no pin is touched
    assert kept(run) == pins and run.allocation == allocation
    if changed:                                                      # the changed basis is admitted afresh only
        refused(orch.reserve(FIT1), "admission_not_durable")
        done(orch.begin(evidence_of(fit), store_of(fit)))
        done(orch.persist(FIT1))
    done(orch.reserve(FIT1))
    assert desk.kinds()[-1] == "l1" and desk.kinds().count("l1") == 1


PRIOR = {"read": "prior_fit_held", "breach": "prior_fit_contradicted", "damage": "capture_tail_held"}


@pytest.mark.parametrize("later", sorted(PRIOR))
def test_the_second_fits_prior_is_derived_again_immediately_before_its_l1(tmp_path, later):
    first, desk, orch = orchestrated(tmp_path)
    first_through(orch, first)
    second = second_of(tmp_path, desk, first)
    done(orch.begin(evidence_of(second), store_of(second)))
    done(orch.persist(FIT2))
    if later == "read":
        first.read("0.198933", read=1020, recorded=1030)             # a later read not yet recorded: pending
    elif later == "breach":
        first.read("0.300000", read=1070, recorded=1080)             # above E_f, recorded: a confirmed breach
        posted(orch, first, 2, now=1100, capture=1110)
    else:
        first.damage = damaged(len(first.captured))
    refused(orch.reserve(FIT2), PRIOR[later])
    assert orch.report(FIT2)["l1_attempts"] == 0 and ("l1", FIT2) not in [call[:2] for call in desk.calls]


@pytest.mark.parametrize("proof", ["missing", "raises", "other_bytes", "operational_kind", "flag", "mapping"])
def test_l1_needs_the_generated_durability_proof_of_the_exact_admission(tmp_path, proof):
    adapters = {"missing": None, "raises": leaked,
                "other_bytes": lambda raw: orc.Durability("0" * 64, orc.GENERATED_DURABILITY),
                "operational_kind": lambda raw: orc.Durability(terms.sha256_hex(raw), "OPERATIONAL"),
                "flag": lambda raw: True,
                "mapping": lambda raw: {"sha256": terms.sha256_hex(raw), "kind": orc.GENERATED_DURABILITY}}
    fit, desk, orch = orchestrated(tmp_path, persist_admission=adapters[proof])
    done(orch.begin(evidence_of(fit), store_of(fit)))
    refused(orch.persist(FIT1), "effect_unavailable" if proof == "missing" else "admission_durability_unproved")
    refused(orch.reserve(FIT1), "admission_not_durable")
    assert desk.calls == [] and orch.report(FIT1)["durability"] is None and fit.row() not in fit.run.pins
    assert "private" not in repr(orch.report(FIT1))


# ---- L1 consumes ----

@pytest.mark.parametrize("append", ["raises", "not_bytes", "empty"])
def test_an_uncertain_l1_is_consuming_held_and_never_retried(tmp_path, append):
    calls = []

    def failing(intent):
        calls.append(intent)
        if append == "raises":
            leaked()
        return None if append == "not_bytes" else b""
    fit, desk, orch = orchestrated(tmp_path, append_l1=failing)
    done(orch.begin(evidence_of(fit), store_of(fit)))
    done(orch.persist(FIT1))
    admission = orch.report(FIT1)["admission_sha256"]
    held(orch.reserve(FIT1), "l1_uncertain")
    assert [intent.admission_sha256 for intent in calls] == [admission]          # bound before the append
    assert calls[0].envelope_total_usd == format(E_F, "f") and calls[0].reservation_usd == "0.1990"
    for action, reason in ((orch.reserve, "l1_consumed"), (orch.bind, "l1_uncertain"), (orch.persist, "l1_consumed"),
                           (orch.place_j0, "unbound"), (orch.submit, "j0_absent"), (orch.stop, "not_stoppable")):
        held(action(FIT1), reason)
    held(orch.begin(evidence_of(fit), store_of(fit)), "l1_consumed")
    report = orch.report(FIT1)
    assert (report["phase"], report["l1_attempts"], report["admission_sha256"]) == ("l1_uncertain", 1, admission)
    assert len(calls) == 1 and desk.kinds() == ["persist"] and "private" not in repr(report)


def test_a_crash_between_l1_and_j0_is_an_orphan_reservation_never_a_second_l1(tmp_path):
    fit, desk, orch = orchestrated(tmp_path)
    done(orch.begin(evidence_of(fit), store_of(fit)))
    done(orch.persist(FIT1))
    done(orch.reserve(FIT1))
    pins = kept(fit.run)
    rows = [{"run_id": RUN, "wave_id": fit.wave}]
    assert authority.orphan_status(rows, None, run_id=RUN, fit=FIT1) == "orphan_reservation"
    restarted = orc.Orchestration(run_id=RUN, cloud_raw=CLOUD_RAW, effects=desk.effects())     # a new process
    refused(restarted.begin(evidence_of(fit), store_of(fit)), "reservation_exists")
    refused(restarted.reserve(FIT1), "admission_not_durable")
    assert desk.kinds().count("l1") == 1 and kept(fit.run) == pins     # the reservation stays exactly as it was


# ---- no cached approval after L1 ----

def _change(fit: LimitedFit, change: str):
    """A generated change of a value that may change after L1; returns its undo."""
    run, row = fit.run, fit.row()
    pin, allocation, tail, now = run.pins.get(row), run.allocation, run.tail, fit.now
    if change == "pin_other":
        run.pins[row] = "0" * 64
    elif change == "pin_missing":
        del run.pins[row]
    elif change == "allocation_m5":
        run.allocation = dataclasses.replace(allocation, m5_sha256="f" * 64)
    elif change == "credit_entry":
        run.tail = dataclasses.replace(tail, credit_entry=dict(OTHER_CREDIT))
    elif change == "balance":
        run.tail = dataclasses.replace(tail, credits_remaining_usd="99.00")
    elif change == "stale_attestation":
        fit.clock(5401)                                              # the t0 - 1800 attestation is 7201 s old

    def undo():
        run.pins[row], run.allocation, run.tail, fit.now = pin, allocation, tail, now
    return undo


AFTER_L1 = {"pin_other": "admission_unbound", "pin_missing": "boundary_failed", "allocation_m5": "allocation_unbound",
            "credit_entry": "credit_entry_unbound", "balance": "guard_basis_changed",
            "stale_attestation": "cash_limit_unattested"}


@pytest.mark.parametrize("change", sorted(AFTER_L1))
def test_values_that_may_change_after_l1_are_rechecked_at_bind_and_immediately_before_j0(tmp_path, change):
    fit, desk, orch = orchestrated(tmp_path)
    admitted(orch, fit)
    undo = _change(fit, change)
    held(orch.place_j0(FIT1), AFTER_L1[change])
    held(orch.bind(FIT1), AFTER_L1[change])
    report = orch.report(FIT1)
    assert (report["phase"], report["j0_placements"]) == ("bound", 0) and "j0" not in desk.kinds()
    assert not (fit.journal / FILES["J0"]).exists()
    undo()                                                           # genuinely resolved: no second L1
    done(orch.place_j0(FIT1))
    assert desk.kinds() == ["persist", "l1", "j0"]


# ---- the submission barrier ----

SUBMISSION = {"deadline": (106, 3600, "submission_outside_deadline"), "window": (6, 590, "window_too_short"),
              "j0_not_captured_yet": (0, 3600, "capture_unbound"), "pin_other": (5, 3600, "admission_unbound"),
              "damaged_tail": (5, 3600, "capture_tail_held")}


@pytest.mark.parametrize("case", sorted(SUBMISSION))
def test_no_submission_outside_the_window_and_deadline_or_on_a_changed_input(tmp_path, case):
    at, end, reason = SUBMISSION[case]
    fit, desk, orch = orchestrated(tmp_path)
    fit.window["end_utc"] = fit.at(end)
    admitted(orch, fit)
    done(orch.place_j0(FIT1))
    if case == "pin_other":
        _change(fit, case)
    elif case == "damaged_tail":
        fit.damage = damaged(1)                                      # after J0's own receipt
    fit.clock(at)
    held(orch.submit(FIT1), reason)
    report = orch.report(FIT1)
    assert (report["phase"], report["submissions"]) == ("j0_placed", 0) and "submit" not in desk.kinds()


def test_one_submission_and_an_uncertain_one_is_held_and_needs_a_proved_identity_to_stop(tmp_path):
    fit, desk, orch = orchestrated(tmp_path)
    submitted(orch, fit)
    held(orch.submit(FIT1), "submission_consumed")
    assert desk.kinds().count("submit") == 1
    other, other_desk, uncertain = orchestrated(tmp_path / "uncertain", submit=leaked)
    admitted(uncertain, other)
    done(uncertain.place_j0(FIT1))
    other.clock(5)
    held(uncertain.submit(FIT1), "submission_uncertain")
    held(uncertain.submit(FIT1), "submission_consumed")
    held(uncertain.stop(FIT1), "identity_absent")                     # no J2 and no lookup: nothing is invented
    other.clock(150)
    other.record("J2", FILES["J2"], j0_sha256=other.sha(FILES["J0"]), app_name=other.app_name, app_id=APP_ID)
    held(uncertain.stop(FIT1), "stop_not_placeable")                  # the accepted journal needs an outcome or gap
    assert "stop" not in other_desk.kinds() and uncertain.report(FIT1)["stop_rounds"] == 0
    assert "private" not in repr(uncertain.report(FIT1))


# ---- the stop ----

def test_stop_rounds_are_bounded_and_an_unproved_stop_is_held_never_stopped(tmp_path):
    fit, desk, orch = orchestrated(tmp_path)
    desk.stop_state = "running"
    submitted(orch, fit)
    client(fit)
    held(orch.stop(FIT1), "stop_absent")
    held(orch.stop(FIT1), "stop_absent")
    desk.stop_state, desk.prove = "stopped", False                    # round 3 is observed stopped, J8 comes later
    held(orch.stop(FIT1), "stop_unknown")
    for _ in range(10):
        held(orch.stop(FIT1), "stop_unknown")                         # no fourth round
    assert [intent.round for intent in desk.stops()] == [1, 2, 3]
    report = orch.report(FIT1)
    assert (report["phase"], report["stop_rounds"], report["stop_polls"]) == ("stop_unknown", 3, {"stop_unknown": 10})
    held(orch.close(FIT1), "stop_unproved")
    assert not (fit.journal / FILES["J12L"]).exists()
    [*_, last] = desk.stops()
    fit.record("J8", FILES["J8"], 300, round=3, intent_sha256=fit.sha(journal.numbered_name("J7I", 3)),
               raw_sha256=fit.sha(journal.numbered_name("J7R", 3)), app_id=APP_ID,
               identity_sha256=last.identity_sha256)
    done(orch.stop(FIT1))                                             # a later proof is recognized; no effect is issued
    report = orch.report(FIT1)
    assert report["phase"] == "stopped" and len(desk.stops()) == 3
    assert report["stop_actions"] == [["HELD", "stop_absent", "submitted", 1], ["HELD", "stop_absent", "submitted", 2],
                                      ["HELD", "stop_unknown", "stop_unknown", 3], ["DONE", None, "stopped", 3]]
    assert len(report["stop_actions"]) <= orc.STOP_RECORDS_MAX
    proof = fit.authorize()                                           # R1: a delayed J8 over contiguous rounds
    assert proof.granted("stopped") and tuple(proof.state.numbered["J7I"]) == (1, 2, 3) and not proof.state.gap


@pytest.mark.parametrize("spent", ["ordinary", "polls", "stop_only"])
def test_the_safety_stop_survives_a_spent_action_budget_and_repeated_unplaceable_polls(tmp_path, spent):
    fit, desk, orch = orchestrated(tmp_path)
    submitted(orch, fit)
    polls = {}
    if spent == "polls":
        for _ in range(orc.ACTIONS_MAX):
            held(orch.stop(FIT1), "identity_absent")
        fit.clock(150)
        identity(fit)
        for _ in range(orc.ACTIONS_MAX):
            held(orch.stop(FIT1), "stop_not_placeable")
        polls = {"identity_absent": orc.ACTIONS_MAX, "stop_not_placeable": orc.ACTIONS_MAX}
    for _ in range(orc.ACTIONS_MAX - len(orch.report(FIT1)["actions"])):
        held(orch.submit(FIT1), "submission_consumed")
    assert orch.bind(FIT1) == orc.Step(FIT1, "bind", orc.HELD, "action_bound", "submitted")    # HELD after L1
    client(fit, j2=spent != "polls")                                  # the outcome appears only now
    if spent == "stop_only":
        _change(fit, "allocation_m5")
    done(orch.stop(FIT1))
    [intent] = desk.stops()
    assert (intent.round, intent.branch, intent.scope) == (1, "after_outcome",
                                                           "stop_only" if spent == "stop_only" else "full")
    report = orch.report(FIT1)
    assert (report["phase"], report["stop_rounds"], len(report["actions"])) == ("stopped", 1, orc.ACTIONS_MAX)
    assert report["stop_actions"] == [["DONE", None, "stopped", 1]] and report["stop_polls"] == polls


OUTAGES = {"allocation_m5": ("stop_only", "allocation_unbound"), "pin_other": ("stop_only", "admission_unbound"),
           "allocation_fails": ("stop_only", "boundary_invalid"), "window_expired": ("full", None),
           "accounting_incomplete": ("full", None)}


@pytest.mark.parametrize("outage", sorted(OUTAGES))
def test_the_safety_stop_never_waits_behind_window_reads_accounting_or_live_admission(tmp_path, outage):
    scope, close_reason = OUTAGES[outage]
    fit, desk, orch = orchestrated(tmp_path)
    submitted(orch, fit)
    client(fit)
    if outage == "allocation_fails":
        fit.run.allocation = None
    elif outage == "window_expired":
        fit.clock(9000)                                              # long after the window's end
    elif outage == "accounting_incomplete":
        fit.run.tail = dataclasses.replace(fit.run.tail, complete=False)
    else:
        _change(fit, outage)
    done(orch.stop(FIT1))
    [intent] = desk.stops()
    assert (intent.scope, intent.branch, intent.app_id) == (scope, "after_outcome", APP_ID)
    assert (intent.identity_sha256, intent.outcome_sha256) == (fit.sha(FILES["J2"]), fit.sha(FILES["J6"]))
    assert orch.report(FIT1)["phase"] == "stopped"
    fit.read("0.198933")
    now = 9000 if outage == "window_expired" else 700
    fit.clock(now)
    step = orch.close(FIT1)
    if close_reason is None:
        done(step)
    else:                                                            # the stop-only context closes nothing
        held(step, close_reason)
        assert not (fit.journal / FILES["J12L"]).exists()


def test_a_damaged_tail_keeps_the_earlier_identity_and_holds_the_unproved_stop(tmp_path):
    fit, desk, orch = orchestrated(tmp_path)
    submitted(orch, fit)
    client(fit)
    fit.damage = damaged(1)                                          # only J0's receipt stays in the prefix
    held(orch.stop(FIT1), "capture_tail_held")
    held(orch.stop(FIT1), "capture_tail_held")
    held(orch.stop(FIT1), "stop_unknown")
    assert [(i.round, i.app_id, i.identity_sha256, i.branch, i.scope) for i in desk.stops()] == [
        (n, APP_ID, fit.sha(FILES["J2"]), "after_outcome", "full") for n in (1, 2, 3)]
    assert orch.report(FIT1)["phase"] == "stop_unknown"


STOP_EFFECTS = {"raises_before": ["stop_effect_failed", "stop_absent", "stop_unknown"],
                "no_op": ["stop_absent", "stop_absent", "stop_unknown"],
                "partial": ["stop_effect_failed", None]}


@pytest.mark.parametrize("effect", sorted(STOP_EFFECTS))
def test_a_stop_effect_that_raised_wrote_nothing_or_wrote_part_never_frees_its_ordinal(tmp_path, effect):
    intents = []

    def first_round(intent):
        intents.append(intent)
        if intent.round > 1:
            desk.stop(intent)
            return
        if effect == "partial":                                       # J7I only, then the adapter fails
            fit.record("J7I", journal.numbered_name("J7I", 1), 180, round=1, app_id=intent.app_id,
                       identity_sha256=intent.identity_sha256, branch=intent.branch,
                       outcome_sha256=intent.outcome_sha256)
            fit.now = max(fit.now, fit.t0_s + 250)
        if effect != "no_op":
            leaked()
    fit, desk, orch = orchestrated(tmp_path, stop=first_round)
    desk.stop_state = "stopped" if effect == "partial" else "running"
    submitted(orch, fit)
    client(fit)
    for reason in STOP_EFFECTS[effect]:
        step = orch.stop(FIT1)
        if reason is None:
            done(step)
        else:
            held(step, reason)
    rounds = [intent.round for intent in intents]
    assert rounds == list(range(1, len(STOP_EFFECTS[effect]) + 1))   # each ordinal once, fixed before its effect
    report = orch.report(FIT1)
    assert report["stop_intents"] == [[i.round, i.branch, i.scope] for i in intents]
    assert report["stop_rounds"] == len(rounds) <= orc.STOP_ROUNDS_MAX
    on_disk = [n for n in (1, 2, 3) if (fit.journal / journal.numbered_name("J7I", n)).exists()]
    proof = fit.authorize()
    if effect == "partial":                                           # round 1's J7I is kept and round 2 proves
        assert (report["phase"], on_disk) == ("stopped", [1, 2])
        assert [i.branch for i in intents] == ["after_outcome", "after_outcome"]
        assert proof.granted("stopped") and tuple(proof.state.numbered["J7I"]) == (1, 2) and not proof.state.gap
        return
    # R1: round 1 is never written again. Rounds 2 and 3 are still issued, but without J7I 1 the journal keeps
    # neither: they are survivors, a gap that withholds the publication, the outcome, the stop proof and the closure.
    assert (report["phase"], on_disk) == ("stop_unknown", [2, 3])
    assert [i.branch for i in intents] == ["after_outcome", "after_outcome", "safety"]    # the gap after round 2
    survivors = {journal.numbered_name("J7I", n) for n in (2, 3)}
    assert proof.state.gap and survivors <= set(proof.state.survivors) and not proof.state.numbered["J7I"]
    assert (proof.grants["publication"].reason, proof.granted("outcome"), proof.grants["stopped"].reason) == (
        "journal_gap", False, "stop_absent")
    [*_, last] = intents                                              # a J8 alone never repairs the missing ordinal
    fit.record("J8", FILES["J8"], 330, round=3, intent_sha256=fit.sha(journal.numbered_name("J7I", 3)),
               raw_sha256=fit.sha(journal.numbered_name("J7R", 3)), app_id=APP_ID,
               identity_sha256=last.identity_sha256)
    held(orch.stop(FIT1), "stop_unknown")
    late = fit.authorize()
    assert FILES["J8"] in late.state.survivors and not late.granted("stopped")
    held(orch.close(FIT1), "stop_unproved")
    assert len(intents) == 3 and "private" not in repr(orch.report(FIT1))


def test_a_stop_round_this_fit_did_not_issue_refuses_and_spends_nothing(tmp_path):
    fit, desk, orch = orchestrated(tmp_path)
    submitted(orch, fit)
    client(fit)
    fit.record("J7I", journal.numbered_name("J7I", 1), 180, round=1, app_id=APP_ID,
               identity_sha256=fit.sha(FILES["J2"]), branch="after_outcome", outcome_sha256=fit.sha(FILES["J6"]))
    fit.clock(250)
    held(orch.stop(FIT1), "stop_rounds_unbound")
    assert desk.stops() == [] and orch.report(FIT1)["stop_rounds"] == 0


@pytest.mark.parametrize("scope", ["full", "stop_only"])
def test_a_malformed_optional_j1_is_a_gap_and_the_bounded_safety_stop_still_proceeds(tmp_path, scope):
    fit, desk, orch = orchestrated(tmp_path)
    submitted(orch, fit)
    fit.put(FILES["J1"], generated({"schema": "not a process record"}))
    fit.clock(150)
    identity(fit)
    if scope == "stop_only":
        _change(fit, "allocation_m5")
    done(orch.stop(FIT1))
    [intent] = desk.stops()
    assert (intent.branch, intent.outcome_sha256, intent.scope, intent.app_id) == ("safety", None, scope, APP_ID)
    fit.read("0.198933")
    fit.clock(700)
    held(orch.close(FIT1), "publication_withheld" if scope == "full" else "allocation_unbound")  # nothing closes
    assert not (fit.journal / FILES["J12L"]).exists()


def _misbind_j6(fit: LimitedFit) -> None:
    """A generated J6 whose follows_sha256 is 64-hex but not the digest of the state it follows; the scan still places
    it, the authority withholds its outcome. Its capture receipt names the rewritten bytes."""
    path = fit.journal / FILES["J6"]
    raw = path.read_bytes()
    doc = json.loads(raw)
    doc["follows_sha256"] = "0" * 64
    rewritten = terms.canonical_bytes(doc, newline=raw.endswith(b"\n"))
    path.write_bytes(rewritten)
    fit.captured[:] = [(name, rewritten if name == FILES["J6"] else body, at) for name, body, at in fit.captured]


@pytest.mark.parametrize("scope", ["full", "stop_only"])
@pytest.mark.parametrize("j6", ["valid", "misbound", "unresolved"])
def test_the_stop_branch_is_the_authoritys_disposition_never_the_placed_j6(tmp_path, monkeypatch, scope, j6):
    seen, accepted = [], orc.authorize

    def spy(*args, **values):
        result = accepted(*args, **values)
        if j6 == "unresolved":                                        # a negative control: no disposition, no guess
            result = dataclasses.replace(result, stop_disposition=None)
        seen.append(result)
        return result
    fit, desk, orch = orchestrated(tmp_path)
    submitted(orch, fit)
    client(fit)
    if j6 == "misbound":
        _misbind_j6(fit)
    if scope == "stop_only":
        _change(fit, "allocation_m5")
    monkeypatch.setattr(orc, "authorize", spy)
    if j6 == "unresolved":
        held(orch.stop(FIT1), "stop_branch_unresolved")
        assert desk.stops() == [] and orch.report(FIT1)["stop_rounds"] == 0
        return
    done(orch.stop(FIT1))
    first = seen[0]                                                   # the authority the round was issued under
    assert first.state.outcome is not None and not first.state.gap   # the scan places J6 either way
    if scope == "stop_only":
        assert first.grants["outcome"].reason == "stop_scope_only"   # no outcome grant is exported
    [intent] = desk.stops()
    after = j6 == "valid"
    disposition = first.stop_disposition
    assert disposition == authority.StopDisposition("after_outcome" if after else "safety", fit.sha(FILES["J2"]),
                                                    fit.sha(FILES["J6"]) if after else None)
    assert (intent.branch, intent.outcome_sha256, intent.identity_sha256, intent.scope) == (
        disposition.branch, disposition.outcome_sha256, disposition.identity_sha256, scope)
    assert orch.report(FIT1)["phase"] == "stopped"


def test_an_uncertain_j0_has_no_identity_to_stop_and_nothing_is_invented(tmp_path):
    fit, desk, orch = orchestrated(tmp_path, place_j0=leaked)
    admitted(orch, fit)
    held(orch.place_j0(FIT1), "j0_uncertain")
    held(orch.place_j0(FIT1), "j0_consumed")
    held(orch.submit(FIT1), "j0_absent")
    held(orch.stop(FIT1), "j0_withheld")
    report = orch.report(FIT1)
    assert (report["phase"], report["j0_placements"], report["submissions"], report["stop_rounds"]) == (
        "j0_uncertain", 1, 0, 0)
    assert desk.kinds() == ["persist", "l1"] and "private" not in repr(report)


# ---- the second fit, the reads and the completion decision ----

def test_the_second_fit_is_admitted_only_on_the_first_fits_state_derived_now(tmp_path):
    assert "prior" not in inspect.signature(orc.Orchestration.begin).parameters     # no caller supplies a prior
    first, desk, orch = orchestrated(tmp_path)
    second = second_of(tmp_path, desk, first)
    refused(orch.begin(evidence_of(second), store_of(second)), "fit_order")
    first_through(orch, first, credit=False)
    refused(orch.begin(evidence_of(second), store_of(second)), "credit_entry_unbound")
    credit_read(first)
    posted(orch, first, 1, now=1000, capture=1010)
    done(orch.begin(evidence_of(second), store_of(second)))
    done(orch.persist(FIT2))
    record = json.loads(desk.stored[orch.report(FIT2)["admission_sha256"]])
    assert record["limited"]["prior"] == limited.prior_binding(first.authorize().limited)


@pytest.mark.parametrize("later", ["read", "damage"])
def test_a_later_first_fit_read_or_damage_holds_the_second_fit_before_j0(tmp_path, later):
    first, desk, orch = orchestrated(tmp_path)
    first_through(orch, first)
    second = second_of(tmp_path, desk, first)
    admitted(orch, second)
    if later == "read":
        first.read("0.100000", read=1450, recorded=1460)
    else:
        first.damage = damaged(len(first.captured))
    held(orch.place_j0(FIT2), "prior_fit_stale" if later == "read" else "capture_tail_held")
    assert ("j0", FIT2) not in desk.calls


def test_a_later_first_fit_breach_holds_completion_and_the_earlier_record_stays(tmp_path):
    first, desk, orch = orchestrated(tmp_path)
    first_through(orch, first)
    second = second_of(tmp_path, desk, first)
    submitted(orch, second)
    client(second)
    done(orch.stop(FIT2))
    second.read("0.150000")
    closed(orch, second)
    decision = orch.completion()
    raw = terms.canonical_bytes(decision["record"], newline=True)
    first.read("0.300000", read=2000, recorded=2010)                  # above E_f: a confirmed breach
    later = orch.completion()
    assert (later["status"], later["reason"], later["record"]) == (orc.HELD, "completion_contradicted", None)
    assert orch.completion_check(raw)["reason"] == "completion_contradicted"


def test_completion_binds_one_run_allocation_and_both_fits_of_this_orchestration(tmp_path):
    first, desk, orch = orchestrated(tmp_path)
    first_through(orch, first)
    pending = orch.completion()
    assert (pending["status"], pending["reason"], pending["written"]) == (orc.HELD, "completion_pending", False)
    elsewhere = store.fit_paths(tmp_path / "elsewhere", "reh-other-1", FIT2)
    second = second_of(tmp_path, desk, first)
    refused(orch.begin(evidence_of(second), store_of(second, paths=elsewhere)), "paths_invalid")
    other = Run(first.t0_s)
    other.allocation = dataclasses.replace(other.allocation, m5_sha256="f" * 64)
    mixed = second_of(tmp_path / "mixed", desk, first, run=other)
    refused(orch.begin(evidence_of(mixed), store_of(mixed)), "allocation_unbound")
    assert orch.completion()["reason"] == "completion_pending"


def test_an_indeterminate_closing_read_holds_and_a_zero_read_never_releases_the_reservation(tmp_path):
    fit, desk, orch = orchestrated(tmp_path)
    submitted(orch, fit)
    client(fit)
    done(orch.stop(FIT1))
    before = kept(fit.run)
    fit.read("0.198933", unit=None)
    fit.clock(700)
    held(orch.close(FIT1), "cost_indeterminate")
    assert not (fit.journal / FILES["J12L"]).exists() and orch.report(FIT1)["phase"] == "stopped"
    assert kept(fit.run)[:3] == before[:3] and desk.kinds().count("l1") == 1   # the reservation stays as it was
    zero, zero_desk, zero_orch = orchestrated(tmp_path / "zero")
    submitted(zero_orch, zero)
    client(zero)
    done(zero_orch.stop(FIT1))
    zero.read("0")
    closed(zero_orch, zero)
    state = zero.authorize().limited
    assert state["liability_usd"] == state["reservation_usd"] == "0.1990"
    assert zero.run.tail.represented_usd[FIT1] == "0.2000" and zero_desk.kinds().count("l1") == 1


# ---- bounds, defaults and the absent routes ----

def test_ordinary_actions_are_counted_and_bounded_and_the_stop_is_not_one_of_them(tmp_path):
    fit, desk, orch = orchestrated(tmp_path)
    done(orch.begin(evidence_of(fit), store_of(fit)))
    for _ in range(orc.ACTIONS_MAX - 1):
        refused(orch.bind(FIT1), "not_reserved")
    assert len(orch.report(FIT1)["actions"]) == orc.ACTIONS_MAX
    assert orch.bind(FIT1) == orc.Step(FIT1, "bind", orc.REFUSED, "action_bound", "admitted")   # REFUSED before L1
    refused(orch.begin(evidence_of(fit), store_of(fit)), "action_bound")
    refused(orch.stop(FIT1), "not_stoppable")                         # counted under its reason, outside the budget
    report = orch.report(FIT1)
    assert len(report["actions"]) == orc.ACTIONS_MAX and desk.calls == []
    assert (report["stop_actions"], report["stop_polls"]) == ([], {"not_stoppable": 1})


def test_every_effect_and_boundary_is_unavailable_by_default(tmp_path):
    assert all(getattr(orc.Effects(), item.name) is None for item in dataclasses.fields(orc.Effects))
    assert [item.name for item in dataclasses.fields(orc.Effects)] == [
        "persist_admission", "append_l1", "place_j0", "submit", "stop"]
    fit = LimitedFit(tmp_path)
    orch = orc.Orchestration(run_id=RUN, cloud_raw=CLOUD_RAW, effects=orc.Effects())
    done(orch.begin(evidence_of(fit), store_of(fit)))
    refused(orch.persist(FIT1), "effect_unavailable")
    bare = orc.Orchestration(run_id=RUN, cloud_raw=CLOUD_RAW, effects=orc.Effects())
    refused(bare.begin(evidence_of(fit), store_of(fit, inputs=authority.CheckedInputs())), "authority_unavailable")
    wrong = orc.Orchestration(run_id=RUN, cloud_raw=CLOUD_RAW, effects=orc.Effects())
    other_paths = store.fit_paths(tmp_path / "other", RUN, FIT2)
    refused(wrong.begin(evidence_of(fit), store_of(fit, paths=other_paths)), "paths_invalid")
    assert wrong.begin(object(), store_of(fit)) == orc.Step("invalid", "begin", orc.REFUSED, "fit_invalid",
                                                            "not_started")
    for values, reason in (({"run_id": RUN, "cloud_raw": "text", "effects": orc.Effects()}, "orchestration_invalid"),
                           ({"run_id": RUN, "cloud_raw": CLOUD_RAW, "effects": {}}, "orchestration_invalid"),
                           ({"run_id": "../x", "cloud_raw": CLOUD_RAW, "effects": orc.Effects()}, "run_invalid")):
        with pytest.raises(terms.RehearsalRefusal, match=f"^{reason}:"):
            orc.Orchestration(**values)


ALLOWED_IMPORTS = {"__future__", "json", "collections.abc", "dataclasses", "typing",
                   "cxr_audit.cloud.rehearsal_authority", "cxr_audit.cloud.rehearsal_journal",
                   "cxr_audit.cloud.rehearsal_limited", "cxr_audit.cloud.rehearsal_store",
                   "cxr_audit.cloud.rehearsal_terms"}


@pytest.mark.parametrize("mode", ["rehearse", "reconcile"])
def test_no_route_sdk_process_clock_or_ledger_code_exists_and_the_cli_still_refuses(capsys, mode):
    from cxr_audit import cli

    tree = ast.parse(Path(orc.__file__).read_text(encoding="utf-8"))
    names = {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    names |= {node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    assert names <= ALLOWED_IMPORTS
    called = {node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", "")
              for node in ast.walk(tree) if isinstance(node, ast.Call)}
    assert not called & {"open", "exec", "eval", "sleep", "system", "Popen", "run", "urlopen", "write_text",
                         "write_bytes", "raw_exclusive", "json_exclusive", "append_row"}
    assert not any(isinstance(node, (ast.While, ast.AsyncFunctionDef, ast.Await)) for node in ast.walk(tree))
    assert "rehearsal_orchestration" not in Path(cli.__file__).read_text(encoding="utf-8")
    assert cli.main(["rehearsal", "--mode", mode, "--fit", FIT1]) == cli.EXIT_REFUSED
    assert capsys.readouterr().err == "rehearsal refused: cloud_route_disabled\n"
