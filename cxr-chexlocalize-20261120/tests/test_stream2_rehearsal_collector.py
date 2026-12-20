"""Generated controls of the A.2b-1 collector and clock model (:mod:`cxr_audit.cloud.rehearsal_collector`) over the
accepted limited_b core and the increment 2b orchestration.

Every journal entry, witness, notification, observation, clock reading and append outcome here is generated from the
limited closure's and the orchestration's fixtures; nothing is a collector process, a durable append, an independent
observation, a clock origin or a synchronization attestation. The accepted predicates run as they are: no control
patches one out. Each control is classified as a positive path, a refusal or a LIMITATION of the current semantics."""
from __future__ import annotations

import ast
import dataclasses
from pathlib import Path

import pytest
from stream2_rehearsal_fixtures import APP_ID, RUN, generated
from test_stream2_rehearsal_limited import FIT1, FIT2, LimitedFit, reason, refuses
from test_stream2_rehearsal_orchestration import (
    admitted,
    client,
    done,
    held,
    orchestrated,
)

from cxr_audit.cloud import rehearsal_authority as authority
from cxr_audit.cloud import rehearsal_collector as col
from cxr_audit.cloud import rehearsal_journal as journal
from cxr_audit.cloud import rehearsal_limited as limited
from cxr_audit.cloud import rehearsal_terms as terms

FILES = journal.FILES
J0, J2, J6, J8, J12L = FILES["J0"], FILES["J2"], FILES["J6"], FILES["J8"], FILES["J12L"]
J7I, J7R = journal.numbered_name("J7I", 1), journal.numbered_name("J7R", 1)
FRAME = f"{journal.RECEIVED}/{journal.FRAME_FILE}"
STOP_ORDER = (J0, J7I, J7R, J8)
FRAME_CAP = 4096                  # a generated frame bound in place of the context's F_cap (about 128 MiB), kept small


def raiser(text: str = "secret supplier text"):
    def supplier(*_):
        raise OSError(text)
    return supplier


def scripted(*values):
    """A generated clock supplier: each reading in turn; an exception instance is raised instead of returned."""
    readings = iter(values)

    def supplier():
        value = next(readings)
        if isinstance(value, Exception):
            raise value
        return value
    return supplier


class Model:
    """One generated limited fit whose ``capture_log`` and ``clock`` roles come only from the model collector once it
    is provisioned (before J0 is placed). A fixture entry written with a capture offset is notified by name at that
    offset while ``auto`` is set; the generated clock only moves forward there."""

    def __init__(self, tmp_path=None, *, fit: LimitedFit | None = None, outcomes: tuple = (), admit: bool = True,
                 **domain):
        self.fit = fit if fit is not None else LimitedFit(tmp_path)
        self.clock = col.ModelClock("generated-fit-clock", lambda: self.fit.now)
        self.collector: col.Collector | None = None
        self.log: col.ModelLog | None = None
        self.outcomes, self.domain_changes = outcomes, domain
        self._fixture_log = self.fit.inputs.capture_log
        self.fit.inputs = dataclasses.replace(self.fit.inputs, clock=self.clock.read, capture_log=self.capture_role)
        self.auto = True
        self.notices: list[col.Notice] = []
        self.observed: list[str] = []
        self.overrides: dict = {}
        put = self.fit.put

        def put_and_notify(name, raw, offset=None):
            put(name, raw, offset)
            if offset is not None and self.auto and self.collector is not None:
                self.fit.now = max(self.fit.now, self.fit.t0_s + offset)
                self.notify(name)
        self.fit.put = put_and_notify
        if admit:
            self.fit.admit()
            self.provision()

    def capture_role(self):
        """Before the collector is provisioned (admission only) the fixture's log; then only the collector's role."""
        if self.collector is None:
            return self._fixture_log()
        return col.collector_inputs(self.collector).capture_log()

    def domain(self, **changes) -> col.Domain:
        values = {"run_id": RUN, "fit": self.fit.fit, "j0_sha256": terms.sha256_hex(self.fit.ctx.j0_bytes()),
                  "frame_cap": self.fit.ctx.lifecycle.f_cap, **self.domain_changes, **changes}
        return col.Domain(**values)

    def provision(self) -> None:
        """C-5: the domain's empty log with its FRESH witness, then its collector, before J0 is placed."""
        assert not (self.fit.journal / J0).exists()
        self.log = col.ModelLog.provision(self.domain(), j0_present=(self.fit.journal / J0).exists(),
                                          outcomes=self.outcomes)
        self.collector = self.start()

    def start(self, *, clock: col.ModelClock | None = None, inventory: tuple = ()) -> col.Collector:
        return col.Collector(self.domain(), clock=clock or self.clock, observe=self.observe, log=self.log,
                             inventory=inventory)

    def observe(self, name: str):
        """The collector's own read: the fixture journal's bytes unless a control supplies another observation."""
        self.observed.append(name)
        if name not in self.overrides:
            return (self.fit.journal / name).read_bytes()
        value = self.overrides[name]
        return value() if callable(value) else value

    def notify(self, name) -> col.Notice:
        notice = self.collector.notify(name)
        self.notices.append(notice)
        return notice

    def close(self, *, now: int = 700, capture: int = 710) -> None:
        self.fit.clock(now)
        authority.write_limited_closure(self.fit.paths, **self.fit.kw())
        self.fit.clock(capture)
        self.notify(J12L)
        self.fit.clock(capture + 50)

    def receipts(self) -> limited.CaptureChain:
        return limited.read_capture_chain(self.log.chunks(), run_id=RUN, fit=self.fit.fit,
                                          j0_sha256=self.domain().j0_sha256, j0_name=J0)

    def ack(self, name: str, seq: int) -> col.Ack:
        return col.Ack(self.domain().root, name, seq)

    def statuses(self) -> list[str]:
        return [notice.status for notice in self.notices]


def stopped(tmp_path, **kw) -> Model:
    model = Model(tmp_path, **kw)
    model.fit.live()
    model.fit.stop()
    return model


def line(model: Model, seq: int, name: str, raw: bytes, utc_s: int, prev: str) -> bytes:
    return limited.receipt_line(run_id=RUN, fit=model.fit.fit, j0_sha256=model.domain().j0_sha256, seq=seq,
                                name=name, raw=raw, utc_s=utc_s, prev=prev)


def witness(model: Model, state: str, lines: tuple[bytes, ...] = (), **changes) -> col.Witness:
    """A generated witness vouching for ``lines`` as the committed prefix of the model's domain."""
    root = model.domain().root
    values = {"root": root, "state": state, "committed": len(lines), "committed_bytes": sum(map(len, lines)),
              "head": terms.sha256_hex(lines[-1]) if lines else root, "j0_present": False, **changes}
    return col.Witness(**values)


def fresh_log(model: Model) -> col.ModelLog:
    """A second provisioned log of the model's domain, made while J0 is still absent."""
    return col.ModelLog.provision(model.domain(), j0_present=(model.fit.journal / J0).exists())


# ---- the positive path, the roles and the bootstrap ----

def test_the_model_collector_feeds_the_accepted_core_through_closure(tmp_path):
    model = Model(tmp_path)
    root = model.domain().root                                    # provisioned FRESH before J0 is placed
    assert (model.log.witness, model.log.size) == (col.Witness(root, col.FRESH, 0, 0, root, False), 0)
    model.fit.live()
    model.fit.stop()
    model.fit.read("0.198933")
    model.close()
    names = (*STOP_ORDER, J12L)
    assert model.notices == [col.Notice("captured", name, model.ack(name, seq)) for seq, name in enumerate(names)]
    chain = model.receipts()
    assert chain.fault is None and tuple(chain.receipts) == names
    assert [chain.receipts[name].utc_s - model.fit.t0_s for name in names] == [1, 180, 190, 200, 710]
    assert all((chain.receipts[name].sha256, chain.receipts[name].bytes) == (model.fit.sha(name),
               len(model.fit.raw(name))) for name in names)              # the collector's own read of each entry
    result = model.fit.authorize()
    assert result.capture_fault is None and result.granted("stopped") and result.granted("closed_limited")
    status = model.collector.status()
    assert (status["held"], status["witness"], status["captured"], status["pending"], status["restart"]) == (
        None, col.STARTED, 5, (), None)
    assert status["clock_floor"] == model.fit.t0_s + 710 and status["unavailable"] == col.UNAVAILABLE_FACTS


def test_no_collector_supplies_no_role_and_a_collector_supplies_only_its_two(tmp_path):
    fields = [item.name for item in dataclasses.fields(authority.CheckedInputs)]
    assert all(getattr(col.collector_inputs(None), name) is None for name in fields)
    model = Model(tmp_path)
    roles = col.collector_inputs(model.collector)
    assert {name for name in fields if getattr(roles, name) is not None} == {"capture_log", "clock"}
    assert roles.clock.__self__ is model.clock is model.collector.clock          # one bound clock identity
    with refuses("collector_invalid"):
        col.collector_inputs(model.log)
    absent = col.ModelClock("generated-absent-clock", None)
    with refuses("clock_unavailable"):
        absent.read()


def started(model: Model, lines: tuple[bytes, ...], **changes) -> col.ModelLog:
    """A generated persisted copy of ``lines`` under a STARTED witness of the model's domain with ``changes``."""
    raw = b"".join(lines)
    return col.ModelLog.persisted(model.domain(), raw, witness=witness(model, col.STARTED, lines, **changes))


def damaged(model: Model, lines: tuple[bytes, ...], state: str, **changes) -> col.ModelLog:
    """A generated persisted copy of ``lines`` with a damaged tail in ``state`` under a STARTED witness with
    ``changes``: half of a line for ``partial``, a complete-looking line of unknown persistence otherwise."""
    suffix = lines[-1][:len(lines[-1]) // 2] if state == "partial" else b'{"generated":"suffix"}\n'
    return col.ModelLog.persisted(model.domain(), b"".join(lines) + suffix, state=state,
                                  witness=witness(model, col.STARTED, lines, **changes))


LOSS_CASES = {   # C-5, R-1 and R-1b: logs the domain may have started in; none justifies a prefix or becomes FRESH
    "missing": (lambda model, lines: None, "capture_log_missing"),
    "constructed": (lambda model, lines: col.ModelLog(model.domain()), "log_witness_unproved"),
    "unknown": (lambda model, lines: col.ModelLog.persisted(model.domain(), b"".join(lines),
                                                            witness=witness(model, col.UNKNOWN, lines)),
                "log_witness_unproved"),
    "unwitnessed_seed": (lambda model, lines: col.ModelLog.persisted(model.domain(), b"".join(lines), witness=None),
                         "log_witness_unproved"),
    "started_empty": (lambda model, lines: started(model, ()), "log_witness_unbound"),
    "count_mismatch": (lambda model, lines: started(model, lines, committed=len(lines) + 1), "log_witness_unbound"),
    "other_root": (lambda model, lines: started(model, lines, root="b" * 64), "log_witness_unbound"),
    "other_head": (lambda model, lines: started(model, lines, head="c" * 64), "log_witness_unbound"),
    "started_after_j0": (lambda model, lines: started(model, lines, j0_present=True), "log_provisioned_after_j0"),
    "damaged_count_partial": (lambda model, lines: damaged(model, lines, "partial", committed=len(lines) + 1),
                              "log_witness_unbound"),   # R-1b: checked before the damaged state is returned
    "damaged_head_partial": (lambda model, lines: damaged(model, lines, "partial", head="c" * 64),
                             "log_witness_unbound"),
    "damaged_root_partial": (lambda model, lines: damaged(model, lines, "partial", root="b" * 64),
                             "log_witness_unbound"),
    "damaged_count_uncertain": (lambda model, lines: damaged(model, lines, "unknown_persistence",
                                                             committed=len(lines) + 1), "log_witness_unbound"),
    "damaged_head_uncertain": (lambda model, lines: damaged(model, lines, "sync_failed", head="c" * 64),
                               "log_witness_unbound"),
    "damaged_after_j0_uncertain": (lambda model, lines: damaged(model, lines, "unknown_persistence",
                                                                j0_present=True), "log_provisioned_after_j0"),
    "after_j0": (lambda model, lines: col.ModelLog.provision(model.domain(), j0_present=True),
                 "log_provisioned_after_j0"),
}


@pytest.mark.parametrize("case", sorted(LOSS_CASES))
def test_a_missing_unwitnessed_or_contradicted_log_justifies_no_prefix_for_the_core_or_an_append(tmp_path, case):
    """R-1: under a bootstrap hold the configured role is refused before its first byte, so the unchanged core proves
    no J0, identity or stop from a copy of a valid full chain; a direct append by that holder is refused too."""
    model = stopped(tmp_path)                                      # J0 and the stop captured in the provisioned log
    assert model.fit.authorize().granted("stopped")               # the justified original proves the stop
    lines = tuple(model.log.prefix().splitlines(keepends=True))   # the exact committed receipt lines
    assert len(lines) == len(STOP_ORDER)
    build, status = LOSS_CASES[case]
    other = build(model, lines)
    before = None if other is None else other.evidence()
    collector = col.Collector(model.domain(), clock=model.clock, observe=model.observe, log=other)
    assert collector.held == status and collector.status()["justified"] is False
    assert collector.notify(J0) == col.Notice("domain_held", None)
    with refuses(status):
        collector.capture_log()
    if other is not None:
        with refuses(status):
            other.append(lines[0], owner=collector)
        assert other.evidence() == before                        # no receipt 0 made again, nothing sanitized
    model.collector = collector                                  # the core's role now comes from this collector
    result = model.fit.authorize()
    assert result.capture_fault == "boundary_failed" and reason(result, "j0") == "capture_tail_held"
    assert reason(result, "identity") == "j0_withheld" and not result.granted("stopped")


@pytest.mark.parametrize(("kept", "state", "fault"), [
    (4, "partial", "capture_partial"), (4, "unknown_persistence", "boundary_failed"),
    (0, "partial", "capture_partial"), (0, "dir_sync_unknown", "boundary_failed"),
])
def test_r1b_a_justified_prefix_with_a_damaged_tail_still_serves_that_prefix_and_its_fault(tmp_path, kept, state,
                                                                                          fault):
    """R-1b positive: a STARTED witness consistent with its prefix justifies it before a genuine damaged tail; with
    ``kept`` 0 it is the first append's empty prefix (count 0, bytes 0, head = the domain root), which proves no J0."""
    model = stopped(tmp_path)
    lines = tuple(model.log.prefix().splitlines(keepends=True))
    prefix = lines[:kept]
    if kept:
        log = damaged(model, prefix, state)
    else:                                                          # the torn or uncertain first append of J0
        suffix = lines[0][:len(lines[0]) // 2] if state == "partial" else lines[0]
        log = col.ModelLog.persisted(model.domain(), suffix, state=state, witness=witness(model, col.STARTED))
    before = log.evidence()
    collector = col.Collector(model.domain(), clock=model.clock, observe=model.observe, log=log)
    assert (collector.held, collector.justified) == (state, True) and log.evidence() == before
    with refuses("capture_tail_held"):
        log.append(lines[0], owner=collector)                       # damage is never appended past or promoted
    model.collector = collector
    result = model.fit.authorize()
    assert result.capture_fault == fault and log.evidence() == before
    if kept:
        assert result.granted("identity") and result.granted("stopped")   # the justified prefix still serves
    else:
        assert reason(result, "j0") == "capture_tail_held" and reason(result, "identity") == "j0_withheld"


# ---- the domain and the notification ----

@pytest.mark.parametrize("change", [
    {"run_id": 1}, {"run_id": ""}, {"run_id": "r" * 65}, {"fit": "vit_b16"}, {"j0_sha256": "A" * 64},
    {"j0_sha256": "a" * 63}, {"frame_cap": 0}, {"frame_cap": True}, {"frame_cap": terms.PER_FIT_BYTES + 1},
])
def test_a_capture_domain_refuses_a_malformed_binding(tmp_path, change):
    model = Model(tmp_path)
    with refuses("collector_domain_invalid"):
        model.domain(**change)


def test_a_collector_bound_to_another_j0_holds_and_appends_nothing(tmp_path):
    model = Model(tmp_path, j0_sha256="a" * 64)
    model.fit.put(J0, model.fit.ctx.j0_bytes(), 1)
    assert model.notices == [col.Notice("j0_unbound", J0)] and model.collector.held == "j0_unbound"
    assert model.log.evidence() == (b"", col.HEALTHY) and model.notify(J0) == col.Notice("domain_held", None)
    assert not model.fit.authorize().granted("j0")


@pytest.mark.parametrize("name", [
    "", "../x.json", ".hidden", "a/b/c.json", "x" * 129, "frames/frame.bin", "received/../x", f"{J0}\n",
    J0.encode(), None, 7, ("received", "frame.bin"),
])
def test_a_notification_is_a_bounded_name_checked_before_any_read(tmp_path, name):
    model = Model(tmp_path)
    assert model.notify(name) == col.Notice("notification_invalid", None)
    assert model.observed == [] and model.log.evidence() == (b"", col.HEALTHY)


def test_nothing_but_j0_is_accepted_before_j0_is_captured(tmp_path):
    model = Model(tmp_path)
    assert model.notify(J2) == col.Notice("j0_not_captured", J2) and model.observed == []


def test_r2_a_pending_or_rejected_j0_never_lets_another_name_take_sequence_0(tmp_path):
    """R-2: while J0 is only pending, another name is refused unadmitted and never read; after J0 is terminally
    rejected nothing is invented, and once J0 is captured at sequence 0 the re-notified name takes sequence 1. Only
    the fixture's own writes place the bound J0 and a valid direct J2 (T-R2: no live path, which would publish and
    record a frame before J0 is proved)."""
    model = Model(tmp_path)
    model.overrides[J0] = raiser()
    model.fit.put(J0, model.fit.ctx.j0_bytes(), 1)                # J0 notified at t0 + 1: its read raises
    model.fit.clock(150)
    model.fit.record("J2", J2, j0_sha256=model.fit.sha(J0), app_name=model.fit.app_name, app_id=APP_ID)
    assert model.notices == [col.Notice("observation_failed", J0)]   # J2 is written with no notification
    model.overrides[J0] = "{}\n"                                  # the next observation of J0 is the wrong type
    assert model.notify(J2) == col.Notice("j0_not_captured", J2) and J2 not in model.observed
    assert model.collector.status()["pending"] == (J0,)           # no hidden queue entry for J2
    assert model.collector.retry() == col.Notice("observation_invalid", J0)
    assert model.collector.status()["pending"] == () and model.log.evidence() == (b"", col.HEALTHY)
    chain = model.receipts()
    assert (dict(chain.receipts), chain.fault) == ({}, None)        # no fake receipt or gap
    del model.overrides[J0]
    assert model.notify(J0) == col.Notice("captured", J0, model.ack(J0, 0))
    assert model.notify(J2) == col.Notice("captured", J2, model.ack(J2, 1))   # explicitly re-notified
    chain = model.receipts()
    assert chain.fault is None and tuple(chain.receipts) == (J0, J2) and model.observed.count(J2) == 1
    assert model.fit.authorize().granted("identity")


def test_duplicate_and_invalid_notification_history_never_starves_a_later_stop_capture(tmp_path):
    model = Model(tmp_path)
    model.fit.live()
    model.auto = False
    model.fit.stop()
    for _ in range(col.NOTIFY_MAX):
        assert model.collector.notify(J0) == col.Notice("duplicate", J0, model.ack(J0, 0))
        model.collector.notify(None)
    assert model.collector.status()["notifications"] == col.NOTIFY_MAX and model.receipts().receipts.keys() == {J0}
    assert [model.notify(name).status for name in (J7I, J7R, J8)] == ["captured"] * 3   # S-7: no admission gate
    assert tuple(model.receipts().receipts) == STOP_ORDER


@pytest.mark.parametrize(("name", "observation", "status", "pending"), [
    (FRAME, lambda model: b"\0" * (model.collector.domain.frame_cap + 1), "observation_invalid", False),
    ("13l_post_closure_1.json", lambda model: b"\0" * (terms.RECORD_MAX + 1), "observation_invalid", False),
    (J7I, lambda model: bytearray(b"{}\n"), "observation_invalid", False),
    (J7I, lambda model: "{}\n", "observation_invalid", False),
    (J7I, lambda model: raiser(), "observation_failed", True),
])
def test_an_observation_is_typed_and_bounded_before_it_is_hashed(tmp_path, name, observation, status, pending):
    """R-8: a wrong-type or over-bound observation is a terminal rejection that leaves the queue; a raising one stays
    pending. Neither makes a receipt or holds the domain."""
    model = Model(tmp_path, frame_cap=FRAME_CAP)
    model.fit.live()
    size = model.log.size
    model.overrides[name] = observation(model)
    assert model.notify(name) == col.Notice(status, name) and "secret" not in repr(model.notices)
    assert model.collector.status()["pending"] == ((name,) if pending else ()) and model.log.size == size
    assert model.collector.held is None and model.log.state == col.HEALTHY     # a known failure is not damage
    assert model.collector.status()["rejections"] == (0 if pending else 1)


def test_an_observation_at_its_bound_is_captured(tmp_path):
    model = Model(tmp_path, frame_cap=FRAME_CAP)
    model.fit.live()
    model.overrides[FRAME] = b"\0" * FRAME_CAP
    assert model.notify(FRAME) == col.Notice("captured", FRAME, model.ack(FRAME, 1))
    assert model.receipts().receipts[FRAME].bytes == FRAME_CAP


def test_the_receipt_binds_the_collectors_own_observation_not_the_writers_bytes(tmp_path):
    model = Model(tmp_path)
    model.fit.live()
    model.overrides[J7R] = b'{"observed":"other bytes"}\n'
    model.fit.stop()
    receipt = model.receipts().receipts[J7R]
    assert receipt.sha256 == terms.sha256_hex(model.overrides[J7R]) != model.fit.sha(J7R)
    assert reason(model.fit.authorize(), "stopped") == "capture_unbound"   # the writer's J7R has no receipt


# ---- order, pending names, rejections, acknowledgements and the three C-3 events ----

def test_r8_an_over_bound_frame_is_rejected_and_dequeued_so_the_stop_behind_it_is_captured(tmp_path):
    model = Model(tmp_path, frame_cap=FRAME_CAP)
    model.fit.live()
    model.overrides[FRAME] = b"\0" * (FRAME_CAP + 1)
    assert model.notify(FRAME) == col.Notice("observation_invalid", FRAME)
    model.fit.stop()                                                     # J7I, J7R and J8 notified after the frame
    assert model.statuses()[-3:] == ["captured"] * 3 and model.collector.status()["pending"] == ()
    assert tuple(model.receipts().receipts) == STOP_ORDER and FRAME not in model.receipts().receipts
    assert model.fit.authorize().granted("stopped")                     # no frame receipt, sequence or time made


def test_r8_a_rejection_dequeued_on_the_way_to_a_later_name_is_reported(tmp_path):
    model = Model(tmp_path, frame_cap=FRAME_CAP)
    model.fit.live()
    model.auto = False
    model.fit.stop()
    model.overrides[J7I] = raiser()
    model.overrides[FRAME] = b"\0" * (FRAME_CAP + 1)
    assert [model.notify(name).status for name in (J7I, FRAME, J7R)] == ["observation_failed", "pending", "pending"]
    del model.overrides[J7I]
    assert model.notify(J8) == col.Notice("captured", J8, model.ack(J8, 3), ((FRAME, "observation_invalid"),))
    assert tuple(model.receipts().receipts) == STOP_ORDER and model.collector.status()["rejections"] == 1


def test_r9_limitation_a_capture_below_an_earlier_core_reading_is_undetected(tmp_path):
    """R-9 LIMITATION, disclosed beside the forward step: the core used t0 + 250 in one operation; with no receipt
    committed at that time, a later separate capture at t0 + 200, still above the committed floor, passes the model."""
    model = Model(tmp_path)
    model.fit.live()                                                     # J0 committed at t0 + 1
    model.auto = False
    model.fit.stop()
    assert model.fit.authorize().granted("identity")                    # the core reads t0 + 250 and decides
    model.fit.clock(200)
    assert model.notify(J7I) == col.Notice("captured", J7I, model.ack(J7I, 1))
    assert model.receipts().receipts[J7I].utc_s == model.fit.t0_s + 200 < model.fit.t0_s + 250
    status = model.collector.status()
    assert status["core_regression"] == col.CORE_REGRESSION == "CORE_READING_REGRESSION_UNDETECTED"
    assert status["clock_floor"] == model.fit.t0_s + 200 and status["forward_step"] == col.FORWARD_STEP


def test_pending_admitted_names_keep_their_order_behind_a_transient_head(tmp_path):
    """R-8 residual: a raising head stays pending and blocks the admitted names behind it, so the stop stalls until a
    fresh retry succeeds; a refused pending_full name is unadmitted, never read, and needs a new notification."""
    model = Model(tmp_path)
    model.fit.live()
    model.auto = False
    model.fit.stop()
    model.overrides[J7I] = raiser()
    later = tuple(journal.numbered_name("PCC", n) for n in range(1, 7))
    full = journal.numbered_name("PCC", 7)
    assert model.notify(J7I) == col.Notice("observation_failed", J7I)
    assert [model.notify(name).status for name in (J7R, J7R, *later)] == ["pending"] * 8
    assert model.notify(full) == col.Notice("pending_full", full) and full not in model.observed
    assert model.collector.status()["pending"] == (J7I, J7R, *later)
    assert reason(model.fit.authorize(), "stopped") == "capture_unbound"   # the stop-readiness stall is reported
    del model.overrides[J7I]
    assert [model.collector.retry().status for _ in range(3)] == ["captured", "captured", "observation_failed"]
    assert tuple(model.receipts().receipts) == (J0, J7I, J7R) and model.collector.status()["pending"] == later


def test_a_lost_acknowledgement_never_makes_a_second_receipt(tmp_path):
    model = stopped(tmp_path, outcomes=("committed", "ack_lost"))
    assert model.notices[1] == col.Notice("ack_lost", J7I) and model.statuses() == ["captured", "ack_lost",
                                                                                    "captured", "captured"]
    assert tuple(model.receipts().receipts) == tuple(model.receipts().receipts) == STOP_ORDER   # every read: committed
    assert model.notify(J7I) == col.Notice("duplicate", J7I, model.ack(J7I, 1))
    assert tuple(model.receipts().receipts) == STOP_ORDER and model.log.size == len(model.log.evidence()[0])
    assert model.fit.authorize().granted("stopped")


def test_changed_bytes_of_a_captured_name_refuse_that_entry_only(tmp_path):
    model = Model(tmp_path)
    model.fit.live()
    model.auto = False
    model.fit.stop()
    model.notify(J7I)
    model.notify(J7R)
    before = model.log.evidence()
    model.overrides[J7R] = b'{"app_id":"changed"}\n'
    assert model.notify(J7R) == col.Notice("entry_conflict", J7R) and model.collector.held is None
    assert model.log.evidence() == before and model.collector.status()["conflicts"] == (J7R,)   # no second line
    del model.overrides[J7R]
    assert model.notify(J8) == col.Notice("captured", J8, model.ack(J8, 3))      # other names are unaffected
    assert model.fit.authorize().granted("stopped")
    model.overrides[J7R] = b'{"app_id":"changed"}\n'                    # the writer's bytes changed too
    (model.fit.journal / J7R).chmod(0o644)
    (model.fit.journal / J7R).write_bytes(model.overrides[J7R])
    assert reason(model.fit.authorize(), "stopped") == "capture_unbound"   # the consumer refuses the changed entry


def test_a_persisted_second_line_for_one_name_is_a_preserved_log_fault(tmp_path):
    model = Model(tmp_path)
    j0 = model.fit.ctx.j0_bytes()
    first = line(model, 0, J0, j0, model.fit.t0_s + 1, model.domain().root)
    second = line(model, 1, J2, b"{}\n", model.fit.t0_s + 2, terms.sha256_hex(first))
    third = line(model, 2, J2, b"{}\n", model.fit.t0_s + 3, terms.sha256_hex(second))   # J2 captured twice
    persisted = col.ModelLog.persisted(model.domain(), first + second + third,
                                       witness=witness(model, col.STARTED, (first, second, third)))
    collector = col.Collector(model.domain(), clock=model.clock, observe=model.observe, log=persisted)
    chain = limited.read_capture_chain(persisted.chunks(), run_id=RUN, fit=FIT1, j0_sha256=model.domain().j0_sha256,
                                       j0_name=J0)
    assert (chain.fault, tuple(chain.receipts)) == ("capture_unbound", (J0, J2)) and collector.held == "capture_unbound"
    assert persisted.evidence() == (first + second + third, col.HEALTHY)       # preserved, never deduplicated


def test_a_late_observation_can_make_the_stop_ordering_refuse(tmp_path):
    model = Model(tmp_path)
    model.fit.live()
    model.auto = False
    model.fit.stop()
    for name in (J7I, J8, J7R):                                        # the writer notifies J8 before J7R
        model.notify(name)
    chain = model.receipts()
    assert tuple(chain.receipts) == (J0, J7I, J8, J7R)                  # in notification order, never reordered
    assert {chain.receipts[name].utc_s for name in (J7I, J8, J7R)} == {model.fit.t0_s + 250}
    assert reason(model.fit.authorize(), "stopped") == "stop_timing"


def test_limitation_capture_order_can_pass_although_the_raw_stop_observation_existed_first(tmp_path):
    """C-2 LIMITATION, not a causal proof: the generated history writes the raw stop observation J7R before its intent
    J7I, then notifies them in the accepted order; the consumer's ordering check passes on capture order alone."""
    model = Model(tmp_path)
    model.fit.live()
    model.auto = False
    identity, history = model.fit.sha(J2), []
    model.fit.put(J7R, generated({"app_id": APP_ID, "state": "stopped"}))
    history.append(J7R)
    model.fit.record("J7I", J7I, round=1, app_id=APP_ID, identity_sha256=identity, branch="after_outcome",
                     outcome_sha256=model.fit.sha(J6))
    history.append(J7I)
    model.fit.record("J8", J8, round=1, intent_sha256=model.fit.sha(J7I), raw_sha256=model.fit.sha(J7R),
                     app_id=APP_ID, identity_sha256=identity)
    history.append(J8)
    model.fit.clock(250)
    assert [model.notify(name).status for name in (J7I, J7R, J8)] == ["captured"] * 3
    assert history.index(J7R) < history.index(J7I) and tuple(model.receipts().receipts) == STOP_ORDER
    assert model.fit.authorize().granted("stopped")                     # the earlier creation is invisible to it


# ---- the clock ----

@pytest.mark.parametrize(("bad", "status"), [
    (OSError("secret supplier text"), "clock_unavailable"),
    (True, "clock_invalid"), (1.0, "clock_invalid"), ("1", "clock_invalid"), (-1, "clock_invalid"),
])
def test_a_bad_clock_reading_refuses_that_attempt_only_and_a_fresh_valid_one_captures(tmp_path, bad, status):
    model = Model(tmp_path)
    log = fresh_log(model)                                              # provisioned while J0 is absent
    model.fit.put(J0, model.fit.ctx.j0_bytes())
    good = model.fit.t0_s + 1
    clock = col.ModelClock("generated-test-clock", scripted(bad, good))
    other = col.Collector(model.domain(), clock=clock, observe=model.observe, log=log)
    assert other.notify(J0) == col.Notice(status, J0) and "secret" not in repr(other.status())
    assert other.status()["pending"] == (J0,) and other.log.evidence() == (b"", col.HEALTHY)
    assert other.retry() == col.Notice("captured", J0, col.Ack(model.domain().root, J0, 0))   # no sticky fault
    assert model.observed == [J0, J0]                                  # the retry read the bytes afresh


def test_the_committed_floor_stalls_a_backward_reading_and_an_uncommitted_reading_sets_no_floor(tmp_path):
    model = Model(tmp_path, outcomes=("committed", "no_append"))
    model.fit.clock(1000)
    model.fit.put(J0, model.fit.ctx.j0_bytes(), 1)                      # J0 committed at t0 + 1000
    model.fit.clock(10)                                                 # the clock goes back below the floor
    assert reason(model.fit.authorize(), "j0") == "capture_unbound"     # a receipt dated after the core's now
    model.fit.record("J2", J2, j0_sha256=model.fit.sha(J0), app_name=model.fit.app_name, app_id=APP_ID)
    assert model.notify(J2) == col.Notice("clock_backward", J2)        # held below the committed floor, pending
    model.fit.clock(5000)
    assert model.collector.retry() == col.Notice("no_append", J2)      # an uncommitted reading at t0 + 5000
    assert model.collector.status()["clock_floor"] == model.fit.t0_s + 1000
    model.fit.clock(2000)                                               # below 5000, at or above the floor
    assert model.collector.retry().status == "captured"
    assert model.receipts().receipts[J2].utc_s == model.fit.t0_s + 2000


def test_a_forward_clock_step_is_undetected_and_disclosed(tmp_path):
    model = Model(tmp_path)
    log = fresh_log(model)
    model.fit.put(J0, model.fit.ctx.j0_bytes())
    clock = col.ModelClock("generated-test-clock", scripted(10**9))
    other = col.Collector(model.domain(), clock=clock, observe=model.observe, log=log)
    assert other.notify(J0).status == "captured" and other.status()["forward_step"] == col.FORWARD_STEP
    chain = limited.read_capture_chain(other.capture_log(), run_id=RUN, fit=FIT1,
                                       j0_sha256=model.domain().j0_sha256, j0_name=J0)
    assert chain.receipts[J0].utc_s == 10**9 and other.status()["clock_floor"] == 10**9


# ---- the append outcomes, conditional prefix safety, transient reads and the restart ----

@pytest.mark.parametrize(("outcome", "at", "granted", "withheld", "fault"), [
    ("partial", 4, ("j0", "identity", "stopped"), "closed_limited", "capture_partial"),   # after the stop receipts
    ("unknown_persistence", 4, ("j0", "identity", "stopped"), "closed_limited", "boundary_failed"),
    ("sync_failed", 2, ("j0", "identity"), "stopped", "boundary_failed"),     # J7R: the stop is never proved
    ("partial", 1, ("j0", "identity"), "stopped", "capture_partial"),         # J7I
    ("dir_sync_unknown", 0, (), "j0", "boundary_failed"),                      # J0: no identity at all
    ("partial", 0, (), "j0", "capture_partial"),
])
def test_append_damage_holds_the_fit_and_its_prefix_proves_only_what_precedes_it(tmp_path, outcome, at, granted,
                                                                                 withheld, fault):
    model = Model(tmp_path, outcomes=("committed",) * at + (outcome,))
    if at == 0:
        model.fit.put(J0, model.fit.ctx.j0_bytes(), 1)
    else:
        model.fit.live()
        model.fit.stop()
        if at == 4:
            model.fit.read("0.198933")
            model.close()
    assert model.statuses()[at] == outcome and model.collector.held == outcome
    assert set(model.statuses()[at + 1:]) <= {"domain_held"}            # nothing is captured after the damage
    raw, state = model.log.evidence()
    assert state == outcome and len(raw) > model.log.size                # the exact suffix is kept, never trimmed
    result = model.fit.authorize()
    assert all(result.granted(name) for name in granted) and reason(result, withheld) == "capture_tail_held"
    assert result.capture_fault == fault == model.receipts().fault
    if at == 0:
        assert reason(result, "identity") == "j0_withheld"               # C-4: no J0 receipt, no identity
        again = col.Collector(model.domain(), clock=model.clock, observe=model.observe, log=fresh_log(model))
        assert again.held == "log_provisioned_after_j0"                  # provisioning again bypasses nothing
    model.collector.release()
    model.collector = model.start(inventory=(J0,))
    assert model.collector.held == outcome and model.collector.inventory == (col.Notice("domain_held", None),)
    assert model.log.evidence() == (raw, state) and model.receipts().fault == fault    # a restart clears nothing


def test_a_transient_log_read_failure_is_not_damage(tmp_path):
    model = stopped(tmp_path)
    model.log.fail_next_read()
    first = model.fit.authorize()
    assert first.capture_fault == "boundary_failed" and first.granted("stopped")   # its prefix still serves the stop
    again = model.fit.authorize()
    assert again.capture_fault is None and model.log.state == col.HEALTHY and model.collector.held is None


def test_a_known_no_append_keeps_the_name_pending_and_observes_it_again_at_a_later_time(tmp_path):
    model = stopped(tmp_path, outcomes=("committed", "no_append"))
    assert model.statuses() == ["captured", "no_append", "captured", "captured"]
    chain = model.receipts()
    assert tuple(chain.receipts) == STOP_ORDER and chain.receipts[J7I].utc_s == model.fit.t0_s + 190   # never 180
    assert model.fit.authorize().granted("stopped")


def test_a_restart_keeps_the_domain_and_sequence_and_observes_only_an_explicit_inventory(tmp_path):
    model = Model(tmp_path)
    model.fit.live()
    model.auto = False
    model.fit.stop()
    model.notify(J7I)
    model.notify(J7R)
    first = model.collector
    assert first.status()["restart"] is None
    first.release()
    assert first.notify(J8) == col.Notice("collector_released", None)
    model.collector = model.start(inventory=(J8, J7I))
    assert model.collector.inventory == (col.Notice("captured", J8, model.ack(J8, 3)),
                                         col.Notice("duplicate", J7I, model.ack(J7I, 1)))
    assert model.collector.status()["restart"] == {"clock_history": col.CLOCK_HISTORY, "pending": col.PENDING_LOST}
    assert tuple(model.receipts().receipts) == STOP_ORDER and model.fit.authorize().granted("stopped")


def test_s2_an_entry_conflict_is_instance_memory_and_a_restart_re_detects_it_without_blocking_others(tmp_path):
    """S-2: no tombstone survives a restart; the original receipt stands, the changed entry is a mismatch again when
    re-read, and unrelated names are captured before and after the restart."""
    model = Model(tmp_path)
    model.fit.live()
    model.auto = False
    model.fit.stop()
    model.notify(J7I)
    model.notify(J7R)
    model.overrides[J7R] = b'{"app_id":"changed"}\n'
    assert model.notify(J7R) == col.Notice("entry_conflict", J7R) and model.collector.status()["conflicts"] == (J7R,)
    model.collector.release()
    model.collector = model.start()
    assert model.collector.status()["conflicts"] == () and model.collector.held is None   # not durable
    assert model.notify(J7R) == col.Notice("entry_conflict", J7R)      # re-detected by the fresh read
    assert model.notify(J8) == col.Notice("captured", J8, model.ack(J8, 3))
    receipt = model.receipts().receipts[J7R]
    assert receipt.seq == 2 and receipt.sha256 == model.fit.sha(J7R) and tuple(model.receipts().receipts) == STOP_ORDER


def test_a_restart_refuses_a_clock_behind_the_last_committed_receipt(tmp_path):
    model = Model(tmp_path)
    model.fit.live()
    size = model.log.size
    model.collector.release()
    behind = col.ModelClock("generated-restart-clock", lambda: model.fit.t0_s)        # J0 was captured at t0 + 1
    model.collector = model.start(clock=behind, inventory=(J2,))
    assert model.collector.inventory == (col.Notice("clock_backward", J2),) and model.log.size == size
    assert model.collector.status()["pending"] == (J2,) and model.collector.held is None


# ---- C-4 through the orchestration ----

def test_c4_direct_j2_identity_holds_without_a_j2_receipt(tmp_path):
    """C-4 current semantics, not a writer rule: a valid J0 receipt and a placed direct J2 prove the identity; the
    consumer parses J2 and never captures it."""
    model = Model(tmp_path)
    model.fit.live()
    result = model.fit.authorize()
    assert result.granted("identity") and J2 not in model.receipts().receipts and model.receipts().fault is None


def orchestrated_model(tmp_path, outcomes: tuple):
    fit, desk, orch = orchestrated(tmp_path)
    model = Model(fit=fit, outcomes=outcomes, admit=False)
    admitted(orch, fit)
    model.provision()
    done(orch.place_j0(FIT1))
    return model, desk, orch


def test_c4_a_fault_before_the_j0_receipt_issues_no_stop_effect(tmp_path):
    model, desk, orch = orchestrated_model(tmp_path, ("dir_sync_unknown",))
    assert model.collector.held == "dir_sync_unknown"
    held(orch.stop(FIT1), "j0_withheld")                                # no identity under an unproved J0
    assert desk.stops() == [] and orch.report(FIT1)["stop_rounds"] == 0


def test_c4_a_frozen_tail_leaves_new_stop_rounds_unprovable_up_to_stop_unknown(tmp_path):
    """C-4 LIMITATION of an effect attempt: each round consumes its ordinal and invokes the effect boundary, which
    proves no provider call; after the frozen tail no new stop observation becomes a receipt."""
    model, desk, orch = orchestrated_model(tmp_path, ("committed", "unknown_persistence"))
    model.fit.clock(5)
    done(orch.submit(FIT1))
    client(model.fit)                                                    # J2 and the completed outcome
    desk.prove = False
    held(orch.stop(FIT1), "capture_tail_held")                          # round 1: J7I_1's append is uncertain
    held(orch.stop(FIT1), "capture_tail_held")                          # round 2: nothing after the tail is captured
    held(orch.stop(FIT1), "stop_unknown")                               # round 3: the unchanged limit
    held(orch.stop(FIT1), "stop_unknown")                               # no fourth effect
    report = orch.report(FIT1)
    assert [intent.round for intent in desk.stops()] == [1, 2, 3] and report["stop_rounds"] == 3
    assert report["phase"] == "stop_unknown" and tuple(model.receipts().receipts) == (J0,)


# ---- ownership, scripts and purity ----

def test_a_log_has_one_live_appender_and_a_stale_release_never_clears_a_newer_one(tmp_path):
    model = Model(tmp_path)
    with refuses("collector_owner_conflict"):
        model.start()
    first = model.collector
    first.release()
    second = model.start()
    first.release()                                                      # S-5: stale and idempotent
    assert model.log.owner is second and first.notify(J0) == col.Notice("collector_released", None)
    with refuses("collector_owner_conflict"):
        model.start()
    with refuses("collector_owner_conflict"):
        model.log.append(b"{}\n", owner=first)
    second.release()
    with refuses("collector_domain_conflict"):
        col.Collector(model.domain(fit=FIT2), clock=model.clock, observe=model.observe, log=model.log)
    assert model.domain(fit=FIT2).root != model.domain().root


SCRIPTS = {   # each refused as collector_script_invalid before anything is sliced or kept
    "outcome": lambda model: col.ModelLog(model.domain(), outcomes=("bogus",)),
    "outcome_list": lambda model: col.ModelLog(model.domain(), outcomes=["committed"]),
    "outcomes_513": lambda model: col.ModelLog(model.domain(), outcomes=("committed",) * 513),
    "domain": lambda model: col.ModelLog("d"),
    "seed_type": lambda model: col.ModelLog.persisted(model.domain(), "{}\n", witness=None),
    "seed_bound": lambda model: col.ModelLog.persisted(model.domain(), b"\0" * (513 * 1024 + 1), witness=None),
    "seed_state": lambda model: col.ModelLog.persisted(model.domain(), b"", witness=None, state="bogus"),
    "seed_witness": lambda model: col.ModelLog.persisted(model.domain(), b"", witness="started"),
    "healthy_unjustified": lambda model: col.ModelLog.persisted(model.domain(), b"{}\n",
                                                                witness=witness(model, col.STARTED)),
    "past_the_seed": lambda model: col.ModelLog.persisted(model.domain(), b"", state="unknown_persistence",
                                                          witness=witness(model, col.STARTED, (b"{}\n",))),
    "witness_state": lambda model: witness(model, "bogus"),
    "witness_root": lambda model: witness(model, col.FRESH, root="A" * 64),
    "witness_count": lambda model: witness(model, col.FRESH, committed=-1),
    "witness_fact": lambda model: witness(model, col.FRESH, j0_present=1),
    "dir_sync_after_commit": lambda model: col.ModelLog(model.domain(), outcomes=("committed", "dir_sync_unknown")),
    "dir_sync_after_ack_lost": lambda model: col.ModelLog(model.domain(),
                                                          outcomes=("ack_lost", "no_append", "dir_sync_unknown")),
}


@pytest.mark.parametrize("case", sorted(SCRIPTS))
def test_a_model_log_its_seed_and_its_witness_are_bounded_generated_scripts(tmp_path, case):
    model = Model(tmp_path)
    with refuses("collector_script_invalid"):
        SCRIPTS[case](model)


def valid_chain(model: Model, count: int) -> tuple[bytes, ...]:
    """A generated valid receipt chain of ``count`` lines: the domain's J0 as receipt 0, then unique bounded names,
    each line linked to the previous one, at nondecreasing times."""
    lines, prev = [], model.domain().root
    for seq in range(count):
        name, raw = (J0, model.fit.ctx.j0_bytes()) if seq == 0 else (f"generated_{seq}.json", b"{}\n")
        lines.append(line(model, seq, name, raw, model.fit.t0_s + 1 + seq, prev))
        prev = terms.sha256_hex(lines[-1])
    return tuple(lines)


@pytest.mark.parametrize(("raw", "status"), [
    (b"{}", "capture_line_invalid"), ("{}\n", "capture_line_invalid"), (b"", "capture_line_invalid"),
    (b"x" * 1024 + b"\n", "capture_line_invalid"), (None, "capture_log_too_large"),
])
def test_a_direct_append_is_checked_at_the_mutation_boundary(tmp_path, raw, status):
    model = Model(tmp_path)
    log, owner = model.log, model.collector
    if status == "capture_log_too_large":                               # a valid generated chain at its 512 bound
        lines = valid_chain(model, limited.CAPTURE_COUNT_MAX)
        log = col.ModelLog.persisted(model.domain(), b"".join(lines), witness=witness(model, col.STARTED, lines))
        owner = col.Collector(model.domain(), clock=model.clock, observe=model.observe, log=log)
        assert (owner.held, owner.justified, owner.status()["captured"]) == (None, True, limited.CAPTURE_COUNT_MAX)
        raw = line(model, limited.CAPTURE_COUNT_MAX, "generated_512.json", b"{}\n", model.fit.t0_s + 600,
                   terms.sha256_hex(lines[-1]))                          # one more bounded, valid receipt
    before = (log.evidence(), log.size, log.owner, log._attempts, owner.status()["clock_floor"])
    with refuses(status):
        log.append(raw, owner=owner)
    assert (log.evidence(), log.size, log.owner, log._attempts, owner.status()["clock_floor"]) == before
    assert log.state == col.HEALTHY                                     # nothing was retained


def test_cn2_a_folder_entry_script_after_a_committed_slot_is_refused_before_any_owner_or_inventory(tmp_path):
    """CN-2: the constructor-inventory path the reviewers traced (J0 committed, a release, then a restart whose
    inventory reaches a ``dir_sync_unknown`` slot) cannot arise: such a script is refused when its log is built, so
    no owner, claim, inventory or notification exists; the released log keeps no orphaned owner."""
    model = Model(tmp_path)
    model.fit.live()
    model.collector.release()
    claims, evidence = model.log.claims, model.log.evidence()
    for outcomes in (("committed", "dir_sync_unknown"), ("ack_lost", "no_append", "dir_sync_unknown")):
        with refuses("collector_script_invalid"):
            col.ModelLog(model.domain(), outcomes=outcomes)
        with refuses("collector_script_invalid"):
            col.ModelLog.provision(model.domain(), j0_present=False, outcomes=outcomes)
    assert (model.log.owner, model.log.claims, model.log.evidence()) == (None, claims, evidence)
    model.collector = model.start(inventory=(J2,))                     # the restart is still possible and owns it
    assert model.collector.inventory == (col.Notice("captured", J2, model.ack(J2, 1)),)
    assert model.log.owner is model.collector and model.log.claims == claims + 1
    for outcomes in (("no_append", "dir_sync_unknown"), ("partial", "dir_sync_unknown"), ("dir_sync_unknown",)):
        assert col.ModelLog(model.domain(), outcomes=outcomes).state == col.UNWITNESSED   # valid scripts


def test_a_collector_needs_its_parts(tmp_path):
    model = Model(tmp_path)
    for change in ({"domain": "d"}, {"clock": None}, {"observe": None}, {"log": "log"}, {"inventory": [J0]}):
        values = {"domain": model.domain(), "clock": model.clock, "observe": model.observe,
                  "log": col.ModelLog(model.domain()), "inventory": (), **change}
        with refuses("collector_invalid"):
            col.Collector(values.pop("domain"), **values)


def test_the_model_is_pure_and_unrouted():
    source = Path(col.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    imported |= {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    assert imported == {"__future__", "re", "collections.abc", "dataclasses", "types", "typing",
                        "cxr_audit.cloud.rehearsal_authority", "cxr_audit.cloud.rehearsal_journal",
                        "cxr_audit.cloud.rehearsal_limited", "cxr_audit.cloud.rehearsal_terms"}
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    assert not names & {"open", "exec", "eval", "compile", "__import__", "input", "print"}
    assert col._NAME.pattern == limited._ENTRY.pattern                  # the consumer's receipt-name grammar
    assert "rehearsal_collector" not in (Path(col.__file__).parents[1] / "cli.py").read_text(encoding="utf-8")
