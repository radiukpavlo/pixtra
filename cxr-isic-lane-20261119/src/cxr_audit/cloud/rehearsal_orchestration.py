"""Two-fit rehearsal increment 2b: the generated-only orchestration of the limited_b path (pure coordination, CPU).

Scope: ``requests/20261027-0937_Codex_integrator_to_Stream2_INC2B_GENERATED_ORCHESTRATION_SCOPE_GO_v2.md`` (SHA-256
``2836023019110c4f66bd6d3930e29447a794d34f3fe592c948499c0212e35955``). The rehearsal stays NOT_LAUNCHED: the CLI routes
``rehearse`` and ``reconcile`` still refuse ``cloud_route_disabled`` and nothing here is reachable from them.

* **Coordination only.** :class:`Orchestration` orders the accepted checks of
  :mod:`cxr_audit.cloud.rehearsal_authority`, :mod:`cxr_audit.cloud.rehearsal_limited` and
  :mod:`cxr_audit.cloud.rehearsal_terms` into one state machine per fit. It decides nothing they do not decide: the
  guard, the envelope, the window, the attestation, the reads, the liability and the closure are theirs, called and
  never copied or softened. Every effect is an injected :class:`Effects` adapter; each is ``None`` by default
  (``effect_unavailable``) and no production adapter exists. Every step and report says ``GENERATED_ONLY`` and
  ``NOT_OPERATIONAL``; no flag, callback, boolean or pin turns one into an operational result, an actual rehearsal pass
  or an M-25/M-26 acceptance.
* **Before L1.** :meth:`Orchestration.begin` runs :func:`~cxr_audit.cloud.rehearsal_authority.limited_preflight` (the
  second fit on the first fit's authority derived at that moment) and then
  :func:`~cxr_audit.cloud.rehearsal_terms.ceiling_check` on the envelope re-derived from the same evidence, which must
  be the admitted one. :meth:`Orchestration.persist` needs the durability adapter's proof for the exact admission
  bytes, of the generated kind only (GENERATED_DURABILITY). The actual durable admission storage, the L1 infrastructure
  and the recovery proof (A.3, A-D1) are unavailable: an in-memory value, a returned flag or a receipt from the
  generated adapter is never storage qualification, and a missing or unknown proof refuses.
* **Fresh at the append.** :meth:`Orchestration.reserve` runs the same preflight (the second fit's prior derived again)
  and ceiling immediately before the L1 attempt, so a changed guard, attestation, window, allocation or first fit
  refuses without consuming it. The fresh record must equal the durable admission except for the preflight's own time
  (``checked_utc`` and ``preflight_utc``); otherwise ``admission_basis_changed`` clears the admission, and the fit
  begins and persists again. The durable admission stays the L1 basis, so nothing after L1 is needed before it.
* **L1 consumes.** :meth:`Orchestration.reserve` makes at most one L1 attempt per fit of this orchestration, only after
  a passed preflight and a durable admission. Its intent names the admission before the append; after the append the
  observed row must be pinned to exactly that admission before J0, use or submission (:meth:`Orchestration.bind`), so
  no post-L1 reservation is needed before L1. From the moment the append may have started, any failure is
  ``l1_uncertain``: held, with the reservation and its history kept, never retried, repaired, rolled back or replaced by
  a new App, fit or allocation. A crash between L1 and J0 is an orphan reservation, never an empty ledger, and a
  restarted orchestration's preflight refuses a fit the accounting view already represents (``reservation_exists``).
  One attempt is counted per orchestration only: an append that may not have landed is not detectable here, and one L1
  across processes needs the existing lock admission and the ledger and lock integration (A.4), which are unavailable.
* **No cached approval.** Every barrier re-derives the fit's checked context with
  :func:`~cxr_audit.cloud.rehearsal_authority.fit_context` (the live reservation pin and allocation, the window at L1
  and t0 and the attestation at L1) and runs the accepted predicate: :func:`limited_use_check` after the bind and again
  immediately before J0, :func:`limited_submission_check` at the submission barrier together with J0's deadline, and
  :func:`authorize` for every grant. The second fit's preflight takes the first fit's authority derived at that moment,
  never a saved one, and no caller supplies a prior.
* **Safety first.** :meth:`Orchestration.stop` issues at most STOP_ROUNDS_MAX stop intents. When the full context cannot
  be rebuilt it rebuilds :func:`~cxr_audit.cloud.rehearsal_authority.stop_context` from the bytes fixed at L1, which
  grants only J0, the identity and the stop. Within this process, an expired window, a missing read, the accounting
  view, the first fit's state, the live pin, the allocation or the ordinary action budget does not withhold a stop
  whose identity is proved and that the journal can place. The App, the identity digest, the branch and the outcome
  digest an intent carries come only from the authority's :class:`StopDisposition`, validated under its own snapshot
  as the stop proof validates them; the placed J6 alone never selects a branch, and nothing is invented when the
  identity or the disposition is missing (``stop_branch_unresolved``). Each round takes the next ordinal of this fit's
  own count, fixed before its effect, so an effect that raised, wrote nothing or wrote part of a round never frees its
  ordinal. Before another round is issued, a placed journal round this fit did not issue refuses
  (``stop_rounds_unbound``); a stop the authority already proves is recognized first.
* **A lost ordinal (R1, integrator ruling 1049).** If an issued ordinal's J7I never becomes a placed record, the
  remaining rounds, within the same three, are still issued against the proved identity with the authority's
  disposition. The journal keeps a numbered family only when it is contiguous, so their J7I are survivors: a journal
  gap that withholds the publication, the outcome, the stop proof and the closure, and the fit ends ``stop_unknown``,
  held, with no fourth effect and no completion. Nothing reuses, backfills or repairs the missing ordinal, and a J8
  alone proves nothing. This is the only gap the coordinator's own rounds may cause; it never writes a gap marker.
* **Later proof.** A stop not proved after the last round is HELD (``stop_unknown``): never stopped, deleted, repaired
  or retried. A later call recognizes only a stop the unchanged authority proves, for example a late J8 over
  contiguous rounds. No proof is promised after a missing ordinal or later damage, and none is sought: there is no
  polling, observer or recovery action. Closure, writers, use and submission never accept the stop-only context.
* **Limits.** The state lives in this process only: a new process cannot rebuild a crashed process's post-J0 fit, so its
  recovery stop needs the durable admission storage, the ledger integration and the recovery proof (A.3, A.4, A-D1),
  which are unavailable. A boundary failure is a RehearsalRefusal under the accepted core; any other exception escapes
  the action unrecorded and is never turned into a grant, identity or stop. The authority validates every placed
  round against the outcome grant of the moment it is read, so a gap that appears later can invalidate an earlier
  ``after_outcome`` round (an inherited core residual): no stop is guaranteed provable after arbitrary later damage.
* **Limited stays limited.** Closure and post-closure records are the accepted writers; the completion decision is
  :func:`~cxr_audit.cloud.rehearsal_limited.completion_record` (or :func:`check_completion` for a historical record)
  over the fits' summaries derived now. No RUNL file, ledger row, ``wave_reconciled`` row or liability overlay is
  written, R_f stays reserved, and no NOT_OBSERVABLE field is filled.
* **Bounded.** Each fit keeps at most ACTIONS_MAX ordinary actions; past it every action but the stop refuses
  (``action_bound``, HELD once L1 is consumed). The stop has its own bounded record outside that budget: a stop call
  that issues a round or changes the phase is kept (at most STOP_ROUNDS_MAX + 2 entries), one that changes nothing is
  counted under its fixed reason. STOP_ROUNDS_MAX alone bounds the stop effects. Every refusal is a fixed reason code:
  no adapter, exception or caller text is kept or shown. There is no clock, timer, sleep, polling loop, thread,
  subprocess, network call, SDK, decorator or provider command here; the trusted clock is the accepted ``clock``
  boundary, read only by the accepted predicates.
"""
from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from cxr_audit.cloud.rehearsal_authority import (
    Authority,
    CheckedInputs,
    FitContext,
    LimitedAdmission,
    ProviderReaders,
    StopDisposition,
    authorize,
    fit_context,
    limited_preflight,
    limited_submission_check,
    limited_use_check,
    stop_context,
    write_limited_closure,
    write_post_closure,
)
from cxr_audit.cloud.rehearsal_journal import FILES
from cxr_audit.cloud.rehearsal_limited import check_completion, completion_record
from cxr_audit.cloud.rehearsal_store import FitPaths, LockHandle
from cxr_audit.cloud.rehearsal_terms import (
    FITS,
    PER_FIT_BYTES,
    REHEARSAL_PURPOSE,
    RateEntry,
    RehearsalRefusal,
    ceiling_check,
    check_run_fit,
    decimal_term,
    envelope_rate,
    fit_envelope,
    ledger_reservation,
    pinned_configured_rate,
    read_terms,
    refuse_unless,
    sha256_hex,
    utc_seconds,
)

GENERATED_ONLY = "GENERATED_ONLY"
NOT_OPERATIONAL = "NOT_OPERATIONAL"
# The only durability kind accepted: the generated adapter's. No operational kind exists in this increment (A.3).
GENERATED_DURABILITY = "GENERATED_SYNTHETIC_NOT_OPERATIONAL_STORAGE"
STOP_ROUNDS_MAX = 3            # the three stop rounds of C_CLIENT (rehearsal_terms); no further round, reset or grace
ACTIONS_MAX = 64               # the ordinary actions one fit keeps; past it they refuse, none is dropped
STOP_RECORDS_MAX = STOP_ROUNDS_MAX + 2   # each round, then at most stop_unknown and stopped without a round

# The phases of one fit, in order. A held fit keeps its phase; ``reason`` is the most recent action's, and the causes
# stay in the bounded history.
NOT_STARTED, ADMITTED, DURABLE, L1_STARTED, RESERVED, BOUND = (
    "not_started", "admitted", "durable", "l1_started", "reserved", "bound")
J0_PLACED, SUBMITTED, STOPPED, CLOSED = "j0_placed", "submitted", "stopped", "closed"
# The consuming uncertain phases: each is held and never retried.
L1_UNCERTAIN, J0_UNCERTAIN, SUBMISSION_UNCERTAIN, STOP_UNKNOWN = (
    "l1_uncertain", "j0_uncertain", "submission_uncertain", "stop_unknown")
PHASES = (NOT_STARTED, ADMITTED, DURABLE, L1_STARTED, RESERVED, BOUND, J0_PLACED, SUBMITTED, STOPPED, CLOSED,
          L1_UNCERTAIN, J0_UNCERTAIN, SUBMISSION_UNCERTAIN, STOP_UNKNOWN)
# A stop is attempted only once a J0 may exist; the accepted authority decides whether its identity is proved.
STOPPABLE = (J0_PLACED, J0_UNCERTAIN, SUBMITTED, SUBMISSION_UNCERTAIN)
# DONE: the action happened or its check passed. REFUSED: nothing is consumed (no L1 attempt yet). HELD: this fit has
# consumed its L1 attempt and the action could not proceed; the reservation stays as it is.
DONE, REFUSED, HELD = "DONE", "REFUSED", "HELD"
FULL, STOP_ONLY = "full", "stop_only"


# ---- what a caller supplies: owned generated evidence, the fit's store and the effect adapters ----

@dataclass(frozen=True)
class FitEvidence:
    """The exact evidence bytes of one fit, as owned generated fixtures supply them. No caller-selected real source is
    read: the operational allowlist, manifest and expected-pin boundary (A.5) are unavailable."""
    fit: str
    t0_utc: str
    weights_length: int
    terms_raw: bytes
    terms_sha256: str
    go_ahead_raw: bytes
    source_raw: bytes
    rate_raw: bytes
    window_raw: bytes


@dataclass(frozen=True)
class FitStore:
    """The fit's journal layout, this process's lock of it, and the checked and provider boundaries it is authorized
    under. Every boundary is the accepted one; none is supplied for production."""
    paths: FitPaths
    own: LockHandle
    inputs: CheckedInputs
    readers: ProviderReaders


@dataclass(frozen=True)
class Durability:
    """The durability adapter's proof for one admission record: the SHA-256 of the bytes it holds and its kind."""
    sha256: str
    kind: str


@dataclass(frozen=True)
class L1Intent:
    """The L1 reservation intent, bound to the durable admission before the append is attempted."""
    run_id: str
    fit: str
    admission_sha256: str
    envelope_total_usd: str
    reservation_usd: str              # R_f: the admitted E_f rounded up to the ledger's 4 places


@dataclass(frozen=True)
class J0Intent:
    run_id: str
    fit: str
    name: str
    raw: bytes                        # exactly the checked context's J0 /3 bytes


@dataclass(frozen=True)
class SubmissionIntent:
    """The submission intent at the trusted time the barrier anchored; an operational client would have to bind its
    actual immediate submission to it, which is unavailable here (A.4, A.6)."""
    run_id: str
    fit: str
    app_name: str
    j0_sha256: str
    submit_s: int
    not_after_s: int


@dataclass(frozen=True)
class StopIntent:
    """One stop round: the App, identity and outcome digests the authority proved, and whether it was the full or the
    stop-only context that proved them."""
    run_id: str
    fit: str
    round: int
    app_id: str
    identity_sha256: str
    branch: str
    outcome_sha256: str | None
    scope: str


@dataclass(frozen=True)
class Effects:
    """The injected effect adapters, each unavailable (``None``) by default. Generated tests supply generated ones;
    nothing here implements a filesystem, ledger, provider, client, credential or PI desk boundary."""
    persist_admission: Callable[[bytes], Durability] | None = None
    append_l1: Callable[[L1Intent], bytes] | None = None
    place_j0: Callable[[J0Intent], None] | None = None
    submit: Callable[[SubmissionIntent], None] | None = None
    stop: Callable[[StopIntent], None] | None = None


@dataclass(frozen=True)
class Step:
    """The result of one action. ``reason`` is a fixed code; ``mode`` is always GENERATED_ONLY."""
    fit: str
    action: str
    status: str
    reason: str | None
    phase: str
    mode: str = GENERATED_ONLY


@dataclass
class _Fit:
    evidence: FitEvidence
    store: FitStore
    phase: str = NOT_STARTED
    reason: str | None = None
    admission: LimitedAdmission | None = None
    durability: str | None = None
    row_raw: bytes | None = None
    l1_attempts: int = 0
    j0_placements: int = 0
    submissions: int = 0
    stop_rounds: int = 0
    stop_scope: str | None = None
    history: list[tuple[str, str, str | None]] = field(default_factory=list)
    stop_history: list[tuple[str, str | None, str, int]] = field(default_factory=list)  # status, reason, phase, rounds
    stop_polls: dict[str | None, int] = field(default_factory=dict)   # unchanged stop calls, per fixed reason
    stop_intents: list[StopIntent] = field(default_factory=list)      # each round's intent, fixed before its effect


def _call(function: Any, kind: type, *args: Any) -> Any:
    """An evidence boundary, as the accepted authority calls one: missing, raising or another type grants nothing."""
    refuse_unless(function is not None, "authority_unavailable", "no checked boundary is available")
    try:
        result = function(*args)
    except Exception:  # noqa: BLE001 - a boundary that raises grants nothing; its text is never kept
        raise RehearsalRefusal("boundary_failed", "a boundary failed") from None
    refuse_unless(type(result) is kind, "boundary_invalid", "a boundary returned another type")
    return result


def _reason(result: Authority, name: str) -> str:
    return result.grants[name].reason or f"{name}_withheld"


def _authority(state: _Fit, context: FitContext) -> Authority:
    store = state.store
    return authorize(store.paths, context=context, inputs=store.inputs, readers=store.readers)


def _admission_record(state: _Fit) -> dict:
    return json.loads(state.admission.record)


def _basis(record: bytes) -> dict:
    """An admission record without the preflight's own time: what a fresh preflight must reproduce before L1."""
    doc = json.loads(record)
    del doc["checked_utc"], doc["limited"]["preflight_utc"]
    return doc


def _decision(status: str, reason: str | None, record: dict | None) -> dict:
    return {"mode": GENERATED_ONLY, "operational": NOT_OPERATIONAL, "status": status, "reason": reason,
            "record": record, "written": False}


class Orchestration:
    """One generated limited_b run: the ordered fits, each through its phases under the accepted checks."""

    def __init__(self, *, run_id: str, cloud_raw: bytes, effects: Effects):
        check_run_fit(run_id, FITS[0])
        refuse_unless(type(cloud_raw) is bytes and type(effects) is Effects, "orchestration_invalid",
                      "the orchestration needs the pinned configuration bytes and typed effect adapters")
        self.run_id, self.cloud_raw, self.effects = run_id, cloud_raw, effects
        self._fits: dict[str, _Fit] = {}

    # ---- the actions ----

    def begin(self, evidence: FitEvidence, store: FitStore) -> Step:
        """Preflight and ceiling before any L1. Fits begin in order; before its L1 attempt a fit may begin again on
        genuinely resolved input, which creates no attempt or allowance."""
        fit = getattr(evidence, "fit", None)
        if type(evidence) is not FitEvidence or type(store) is not FitStore or fit not in FITS:
            return Step("invalid", "begin", REFUSED, "fit_invalid", NOT_STARTED)
        state = self._fits.get(fit)
        if state is None:
            first = self._fits.get(FITS[0])
            if fit != FITS[0] and (first is None or first.phase != CLOSED):
                return Step(fit, "begin", REFUSED, "fit_order", NOT_STARTED)
            state = self._fits[fit] = _Fit(evidence, store)
        elif state.l1_attempts == 0 and len(state.history) < ACTIONS_MAX:
            state.evidence, state.store = evidence, store
        return self._act(fit, "begin", self._begin)

    def persist(self, fit: str) -> Step:
        return self._act(fit, "persist", self._persist)

    def reserve(self, fit: str) -> Step:
        return self._act(fit, "reserve", self._reserve)

    def bind(self, fit: str) -> Step:
        return self._act(fit, "bind", self._bind)

    def place_j0(self, fit: str) -> Step:
        return self._act(fit, "place_j0", self._place_j0)

    def submit(self, fit: str) -> Step:
        return self._act(fit, "submit", self._submit)

    def stop(self, fit: str) -> Step:
        """Outside the ordinary action budget (R2B-2): STOP_ROUNDS_MAX bounds its effects, its record is bounded."""
        return self._act(fit, "stop", self._stop, stop=True)

    def close(self, fit: str) -> Step:
        return self._act(fit, "close", self._close)

    def post_closure(self, fit: str) -> Step:
        return self._act(fit, "post_closure", self._post_closure)

    def context(self, fit: str) -> FitContext:
        """The fit's full checked context derived now, for the generated client and journal of a test; it carries no
        approval of its own, and every accepted writer re-authorizes under it."""
        refuse_unless(fit in FITS and fit in self._fits, "fit_not_begun", "the fit has not begun")
        return self._context(self._fits[fit], live=True)

    def completion(self) -> dict:
        """The generated completion decision over both fits' summaries derived now (never a cached one). Nothing is
        written: no RUNL file, ledger row or liability overlay."""
        try:
            record = completion_record(**self._completion_basis())
        except RehearsalRefusal as exc:
            return _decision(HELD, exc.reason, None)
        return _decision(DONE, None, record)

    def completion_check(self, raw: bytes) -> dict:
        """A historical generated completion record against both fits' current summaries derived now; a later read,
        breach or damage holds while the record stays as it was."""
        try:
            liability = check_completion(raw, **self._completion_basis())
        except RehearsalRefusal as exc:
            return _decision(HELD, exc.reason, None)
        return _decision(DONE, None, {"run_liability_usd": format(liability, "f")})

    def report(self, fit: str) -> dict:
        """The fit's bounded, fixed-code state: what happened, never a claim of operation, acceptance or a pass."""
        refuse_unless(fit in FITS and fit in self._fits, "fit_not_begun", "the fit has not begun")
        state = self._fits[fit]
        return {"mode": GENERATED_ONLY, "operational": NOT_OPERATIONAL, "run_id": self.run_id, "fit": fit,
                "phase": state.phase, "reason": state.reason,
                "admission_sha256": None if state.admission is None else state.admission.sha256,
                "durability": state.durability, "l1_attempts": state.l1_attempts,
                "j0_placements": state.j0_placements, "submissions": state.submissions,
                "stop_rounds": state.stop_rounds, "stop_scope": state.stop_scope,
                "actions": [list(entry) for entry in state.history],
                "stop_actions": [list(entry) for entry in state.stop_history],
                "stop_polls": {str(reason): count for reason, count in state.stop_polls.items()},
                "stop_intents": [[i.round, i.branch, i.scope] for i in state.stop_intents]}

    # ---- plumbing ----

    def _act(self, fit: Any, action: str, body: Callable[[_Fit], None], *, stop: bool = False) -> Step:
        state = self._fits.get(fit) if fit in FITS else None
        if state is None:
            return Step(fit if fit in FITS else "invalid", action, REFUSED, "fit_not_begun", NOT_STARTED)
        if not stop and len(state.history) >= ACTIONS_MAX:
            return Step(fit, action, HELD if state.l1_attempts else REFUSED, "action_bound", state.phase)
        before = (state.phase, state.stop_rounds)
        try:
            body(state)
            status, reason = DONE, None
        except RehearsalRefusal as exc:
            status, reason = (HELD if state.l1_attempts else REFUSED), exc.reason
        state.reason = reason
        if not stop:
            state.history.append((action, status, reason))
        elif (state.phase, state.stop_rounds) != before:
            state.stop_history.append((status, reason, state.phase, state.stop_rounds))
        else:                                   # a stop that changed nothing is counted, never kept one by one
            state.stop_polls[reason] = state.stop_polls.get(reason, 0) + 1
        return Step(fit, action, status, reason, state.phase)

    def _context(self, state: _Fit, *, live: bool) -> FitContext:
        """The fit's context from the bytes fixed at L1: the full one with every live check, or the stop-only one."""
        refuse_unless(state.admission is not None and state.row_raw is not None, "l1_absent",
                      "no observed L1 row is bound to this fit's admission")
        ev = state.evidence
        values = {"run_id": self.run_id, "fit": ev.fit, "t0_utc": ev.t0_utc, "weights_length": ev.weights_length,
                  "cloud_raw": self.cloud_raw, "terms_raw": ev.terms_raw, "terms_sha256": ev.terms_sha256,
                  "go_ahead_raw": ev.go_ahead_raw, "ledger_row_raw": state.row_raw, "source_raw": ev.source_raw,
                  "rate_raw": ev.rate_raw, "inputs": state.store.inputs, "admission_raw": state.admission.record,
                  "window_raw": ev.window_raw}
        return fit_context(**values, admission=state.admission) if live else stop_context(**values)

    def _full(self, state: _Fit) -> tuple[FitContext, Authority]:
        context = self._context(state, live=True)
        return context, _authority(state, context)

    def _stop_authority(self, state: _Fit) -> tuple[Authority, str]:
        """The full authority when every live check holds; otherwise the stop-only one from the bytes fixed at L1."""
        try:
            return self._full(state)[1], FULL
        except RehearsalRefusal:
            return _authority(state, self._context(state, live=False)), STOP_ONLY

    def _completion_basis(self) -> dict:
        refuse_unless(all(fit in self._fits and self._fits[fit].phase == CLOSED for fit in FITS),
                      "completion_pending", "both fits must be closed in this orchestration")
        summaries = [self._full(self._fits[fit])[1].limited for fit in FITS]
        allocation = _admission_record(self._fits[FITS[0]])["limited"]["allocation"]
        return {"run_id": self.run_id, "allocation_id": allocation["allocation_id"],
                "m5_sha256": allocation["m5_sha256"], "summaries": summaries}

    # ---- the action bodies ----

    def _begin(self, state: _Fit) -> None:
        refuse_unless(state.l1_attempts == 0, "l1_consumed", "this fit's one L1 attempt is consumed")
        state.admission, state.durability, state.phase = None, None, NOT_STARTED
        state.admission, state.phase = self._admit(state), ADMITTED

    def _admit(self, state: _Fit) -> LimitedAdmission:
        """The preflight (the second fit on the first fit's authority derived now) and then the ceiling."""
        ev, store = state.evidence, state.store
        paths = store.paths
        refuse_unless(type(paths) is FitPaths and paths.fit_dir.name == ev.fit
                      and paths.fit_dir.parent.name == self.run_id, "paths_invalid",
                      "the store is not this run's and fit's layout")
        prior = None if ev.fit == FITS[0] else self._full(self._fits[FITS[0]])[1]
        admission = limited_preflight(run_id=self.run_id, fit=ev.fit, weights_length=ev.weights_length,
                                      cloud_raw=self.cloud_raw, terms_raw=ev.terms_raw, terms_sha256=ev.terms_sha256,
                                      go_ahead_raw=ev.go_ahead_raw, source_raw=ev.source_raw, rate_raw=ev.rate_raw,
                                      window_raw=ev.window_raw, inputs=store.inputs, prior=prior,
                                      purpose=REHEARSAL_PURPOSE)
        self._ceiling(state, admission)
        return admission

    def _ceiling(self, state: _Fit, admission: LimitedAdmission) -> None:
        """The rehearsal ceiling on the envelope re-derived from the admitted evidence, which must be the admitted E_f.
        The first fit counts for the second at its carried liability L_1 (an upper bound, never its actual charge, which
        is NOT_OBSERVABLE) and at the per-fit byte bound (its transported bytes are not observed)."""
        ev, record = state.evidence, json.loads(admission.record)
        terms = read_terms(ev.terms_raw, ev.terms_sha256, purpose=REHEARSAL_PURPOSE)
        entry = _call(state.store.inputs.rate, RateEntry, ev.rate_raw)
        rate = envelope_rate(entry, pinned_configured_rate(self.cloud_raw), launch_date=admission.checked_utc[:10])
        envelope = fit_envelope(ev.fit, terms, rate, weights_length=ev.weights_length)
        refuse_unless(format(envelope.total_usd, "f") == record["envelope_total_usd"], "envelope_unbound",
                      "the re-derived envelope is not the admitted one")
        prior = record["limited"]["prior"]
        ceiling_check(closed_actual_usd=[] if prior is None else [decimal_term(prior["liability_usd"], "liability")],
                      unclosed_envelope_usd=[], new_envelope=envelope,
                      total_bytes=[] if prior is None else [PER_FIT_BYTES])

    def _persist(self, state: _Fit) -> None:
        refuse_unless(state.l1_attempts == 0, "l1_consumed", "this fit's one L1 attempt is consumed")
        refuse_unless(state.phase == ADMITTED and state.admission is not None, "admission_absent",
                      "no passed preflight awaits durability")
        refuse_unless(self.effects.persist_admission is not None, "effect_unavailable",
                      "no durable admission storage is available")
        try:
            proof = self.effects.persist_admission(state.admission.record)
        except Exception:  # noqa: BLE001 - an unproved write is no durability; nothing is consumed before L1
            raise RehearsalRefusal("admission_durability_unproved", "the admission was not proved durable") from None
        refuse_unless(type(proof) is Durability and proof.sha256 == state.admission.sha256
                      and proof.kind == GENERATED_DURABILITY, "admission_durability_unproved",
                      "no durability proof of the generated kind for the exact admission bytes")
        state.durability, state.phase = proof.kind, DURABLE

    def _reserve(self, state: _Fit) -> None:
        refuse_unless(state.l1_attempts == 0, "l1_consumed", "this fit's one L1 attempt is consumed")
        refuse_unless(state.phase == DURABLE and state.admission is not None, "admission_not_durable",
                      "L1 needs a passed preflight and its durable admission first")
        refuse_unless(self.effects.append_l1 is not None, "effect_unavailable", "no L1 append is available")
        # R2B-1: the accepted checks again, immediately before the attempt; a refusal here consumes nothing.
        fresh = self._admit(state)
        if _basis(fresh.record) != _basis(state.admission.record):
            state.admission, state.durability, state.phase = None, None, NOT_STARTED
            raise RehearsalRefusal("admission_basis_changed", "the fresh preflight is not the durable admission")
        total = _admission_record(state)["envelope_total_usd"]
        intent = L1Intent(self.run_id, state.evidence.fit, state.admission.sha256, total,
                          ledger_reservation(decimal_term(total, "envelope")))
        state.l1_attempts, state.phase = 1, L1_STARTED            # consumed from here on, whatever follows
        try:
            row = self.effects.append_l1(intent)
        except Exception:  # noqa: BLE001 - an append that may have started is consuming and held; text never kept
            row = None
        if type(row) is not bytes or not row:
            state.phase = L1_UNCERTAIN
            raise RehearsalRefusal("l1_uncertain", "the L1 append may have happened: held, never retried")
        state.row_raw, state.phase = row, RESERVED

    def _bind(self, state: _Fit) -> None:
        """The observed L1 row pinned to the stored admission, and every value that may change after L1 checked now.
        Repeatable on genuinely resolved input; it never makes another L1 attempt."""
        refuse_unless(state.phase != L1_UNCERTAIN, L1_UNCERTAIN, "an uncertain L1 is held, never bound")
        refuse_unless(state.phase in (RESERVED, BOUND), "not_reserved", "only a reserved fit is bound")
        context = self._context(state, live=True)
        limited_use_check(context, state.store.inputs, state.row_raw)
        state.phase = BOUND

    def _place_j0(self, state: _Fit) -> None:
        refuse_unless(state.j0_placements == 0, "j0_consumed", "this fit's J0 was already attempted")
        refuse_unless(state.phase == BOUND, "unbound", "J0 needs the bound reservation")
        context = self._context(state, live=True)
        limited_use_check(context, state.store.inputs, state.row_raw)   # immediately before J0, again
        refuse_unless(self.effects.place_j0 is not None, "effect_unavailable", "no J0 placement is available")
        state.j0_placements = 1
        try:
            self.effects.place_j0(J0Intent(self.run_id, context.fit, FILES["J0"], context.j0_bytes()))
        except Exception:  # noqa: BLE001 - a J0 that may exist is held; it is never placed again
            state.phase = J0_UNCERTAIN
            raise RehearsalRefusal("j0_uncertain", "J0 may have been placed: held, never placed again") from None
        state.phase = J0_PLACED

    def _submit(self, state: _Fit) -> None:
        refuse_unless(state.submissions == 0, "submission_consumed", "this fit's submission was already attempted")
        refuse_unless(state.phase == J0_PLACED, "j0_absent", "a submission needs this fit's placed J0")
        context, result = self._full(state)
        refuse_unless(result.granted("j0"), _reason(result, "j0"), "J0 is not placed and captured")
        at = limited_submission_check(context, state.store.inputs, state.evidence.window_raw, state.row_raw)
        not_after = utc_seconds(context.j0_record()["not_after_utc"], "not after")
        refuse_unless(context.t0_s <= at <= not_after, "submission_outside_deadline",
                      "the anchored submission time is before t0 or after J0's deadline")
        refuse_unless(self.effects.submit is not None, "effect_unavailable", "no submission route is available")
        state.submissions = 1
        try:
            self.effects.submit(SubmissionIntent(self.run_id, context.fit, context.app_name,
                                                 sha256_hex(context.j0_bytes()), at, not_after))
        except Exception:  # noqa: BLE001 - a submission that may have happened is held; never submitted again
            state.phase = SUBMISSION_UNCERTAIN
            raise RehearsalRefusal("submission_uncertain", "the submission may have happened: stop it") from None
        state.phase = SUBMITTED

    def _stop(self, state: _Fit) -> None:
        refuse_unless(state.phase in (*STOPPABLE, STOP_UNKNOWN), "not_stoppable", "no J0 of this fit may exist yet")
        result, scope = self._stop_authority(state)
        state.stop_scope = scope
        refuse_unless(result.granted("identity"), _reason(result, "identity"),
                      "no App identity is proved under a placed and captured J0: nothing is invented")
        if result.granted("stopped"):                       # also recognized after stop_unknown; no effect is issued
            state.phase = STOPPED
            return
        if state.phase == STOP_UNKNOWN or state.stop_rounds >= STOP_ROUNDS_MAX:
            state.phase = STOP_UNKNOWN
            raise RehearsalRefusal(STOP_UNKNOWN, "the stop rounds are exhausted: held, never stopped or deleted")
        journal = result.state
        # R2B-4: every placed round is one this fit issued; the next ordinal is this fit's own count, not the journal's.
        refuse_unless(set(journal.numbered["J7I"]) <= set(range(1, state.stop_rounds + 1)), "stop_rounds_unbound",
                      "the journal holds a stop round this fit did not issue")
        refuse_unless(journal.outcome is not None or journal.gap, "stop_not_placeable",
                      "the accepted journal places a stop only after an outcome or under a gap")
        # R2B-3: the branch, outcome and identity digests the authority validated under its own snapshot.
        disposition = result.stop_disposition
        refuse_unless(type(disposition) is StopDisposition, "stop_branch_unresolved",
                      "the authority does not resolve the stop branch: no branch is guessed")
        refuse_unless(self.effects.stop is not None, "effect_unavailable", "no stop route is available")
        n = state.stop_rounds + 1
        intent = StopIntent(self.run_id, state.evidence.fit, n, result.app_id, disposition.identity_sha256,
                            disposition.branch, disposition.outcome_sha256, scope)
        state.stop_rounds = n                               # consumed before the effect, whatever follows
        state.stop_intents.append(intent)
        failed = False
        try:
            self.effects.stop(intent)
        except Exception:  # noqa: BLE001 - the round is spent; its text is never kept
            failed = True
        again, state.stop_scope = self._stop_authority(state)
        if again.granted("stopped"):
            state.phase = STOPPED
            return
        if n >= STOP_ROUNDS_MAX:
            state.phase = STOP_UNKNOWN
            raise RehearsalRefusal(STOP_UNKNOWN, "the stop was not proved after the last round: held")
        raise RehearsalRefusal("stop_effect_failed" if failed else _reason(again, "stopped"), "the stop is not proved")

    def _close(self, state: _Fit) -> None:
        refuse_unless(state.phase == STOPPED, "stop_unproved", "a limited closure follows the proved stop")
        store = state.store
        write_limited_closure(store.paths, own=store.own, context=self._context(state, live=True),
                              inputs=store.inputs, readers=store.readers)
        state.phase = CLOSED

    def _post_closure(self, state: _Fit) -> None:
        refuse_unless(state.phase == CLOSED, "closure_absent", "post-closure records follow the limited closure")
        store = state.store
        write_post_closure(store.paths, own=store.own, context=self._context(state, live=True),
                           inputs=store.inputs, readers=store.readers)


__all__ = [
    "ACTIONS_MAX",
    "DONE",
    "GENERATED_DURABILITY",
    "GENERATED_ONLY",
    "HELD",
    "NOT_OPERATIONAL",
    "PHASES",
    "REFUSED",
    "STOP_RECORDS_MAX",
    "STOP_ROUNDS_MAX",
    "Durability",
    "Effects",
    "FitEvidence",
    "FitStore",
    "J0Intent",
    "L1Intent",
    "Orchestration",
    "Step",
    "StopIntent",
    "SubmissionIntent",
]
