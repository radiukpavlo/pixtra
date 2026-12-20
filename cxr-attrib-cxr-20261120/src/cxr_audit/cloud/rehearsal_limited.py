"""Two-fit rehearsal, limited synthetic closure under PI D6-Q-OBS B: records, money, liability and receipts (pure, CPU).

Contract: REV6 (``requests/20261026-0833_stream2_to_Codex_integrator_REHEARSAL_CONTRACT_REV6_LIMITED_CLOSURE.md``) and
REV6.1 (``requests/20261026-0905_stream2_to_Codex_integrator_REHEARSAL_CONTRACT_REV6_1_DELTA.md``) as corrected by the
binding rulings R6-1 to R6-6 of ``reviews/20261026_REV6_limited_closure_Codex_integrator_CONTRACT_RULINGS.md`` and by
C-1 to C-5 and N-1 to N-5 of ``reviews/20261026_REV6_1_and_peer_C1_C5_Codex_integrator_ADDENDUM.md``, and by R6-S1 to
R6-S7 of ``reviews/20261026_78ca1f3_REV6_Codex_integrator_OTHER_VENDOR_SOURCE_AUTHOR_review.md`` and
``reviews/20261026_78ca1f3_REV6_Codex_integrator_PEER_DISPOSITION_ADDENDUM.md``. The authority that uses these functions
is :mod:`cxr_audit.cloud.rehearsal_authority`. The rehearsal stays NOT_LAUNCHED.

* **What B permits.** A fit that stopped may close as ``CLOSED_WITH_UNOBSERVED_PROVIDER_FIELDS`` on the PI's first
  post-stop App-level cost read. The attempt census, billed seconds, billing end, retention and deletion, charges
  outside the App's scope and the completeness of the charges stay NOT_OBSERVABLE: their values are ``null`` and their
  label says so. Stopped is not deleted, an absent charge is not zero future charges, and the 300-second scope is
  assumed before launch, never measured after it. A completed limited run satisfies only the M-25/M-26 rehearsal
  prerequisite.
* **Money is exact where it is planned and three-valued where it is displayed (R6-1, C-1).** Envelopes, reservations
  and pre-launch guards are exact. A PI read is the displayed amount v in its displayed unit u, kept as displayed: the
  true amount lies in [max(0, v - u), v + u]. Against an exact bound it is PASS only if v + u is within it, a confirmed
  BREACH only if max(0, v - u) is beyond it, and otherwise INDETERMINATE, which holds. A read without a stated unit is
  INDETERMINATE throughout. A stated unit is a strictly positive power of ten (R6-S6): a zero, negative or other unit is
  no displayed precision and refuses, so exact zero-uncertainty arithmetic never qualifies a PI_SUPPLIED closure. A
  charge divided by the rate is DERIVED_FROM_CHARGE, a diagnostic interval only: it never gates, proves or refutes
  billed seconds or deletion.
* **Liability is kept (R6-2, C-1).** R_f = E_f rounded up to the ledger's 4 places; L_f = max(R_f, v + u of every
  accepted read). A zero read still contributes its u, a lower read never releases R_f, no ``wave_reconciled`` row is
  written, and a later read can only raise L_f. A read without a unit leaves L_f unbounded, which holds. The global
  view counts the excess over what the committed ledger already represents once, or holds.
* **Receipts are a bounded chain (R6-5).** One capture domain per fit, rooted in run, fit and J0, binds each captured
  entry's name, SHA-256, size and capture time in order. The log is streamed under fixed line, count and byte bounds.
  Reading stops at the first fault (R6-S5): the longest validated prefix is kept with the fault, which is sticky. The
  prefix may support identity and the stop; the fault holds closure and every advancement, and nothing after it is
  read, skipped over or resynchronized. A valid chain proves consistency only; it is authority only through the trusted
  boundary, which nothing supplies by default.
* **One run, one allocation (R6-S4).** Each fit's limited state names its run, allocation, M-5 pin, J0 and admission
  record, and the second fit's names the first fit's state it was admitted on. RUNL holds only when both match the
  arguments, each other and that transition.
* **Attempts are a lower bound (R6-5).** Repeated observations of one attempt identity (the marker's task ID) count
  once; two different observations of one identity hold.
"""
from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal, localcontext
from types import MappingProxyType
from typing import Any

from cxr_audit.cloud.rehearsal_frame import check_marker, parse_marker_line
from cxr_audit.cloud.rehearsal_release import FRESHNESS_S
from cxr_audit.cloud.rehearsal_terms import (
    FIT_USD_CAP,
    FITS,
    PER_FIT_BYTES,
    RECORD_MAX,
    SECONDS_CEILING,
    USD_CEILING,
    Envelope,
    RehearsalRefusal,
    canonical_bytes,
    decimal_term,
    ledger_reservation,
    parse_strict,
    refuse_unless,
    sha256_hex,
    utc_seconds,
)

ACCEPTANCE = "limited_b"
CLOSURE_STATUS = "CLOSED_WITH_UNOBSERVED_PROVIDER_FIELDS"
SATISFIES = "M25_M26_REHEARSAL_PREREQUISITE_ONLY"
OBSERVED, PI_SUPPLIED, ASSUMED_UNDER_M4 = "OBSERVED", "PI_SUPPLIED", "ASSUMED_UNDER_M4"
DERIVED_FROM_CHARGE, DERIVED_FROM_BOUND_INPUTS = "DERIVED_FROM_CHARGE", "DERIVED_FROM_BOUND_INPUTS"
NOT_OBSERVABLE = "NOT_OBSERVABLE"
LABELS = (OBSERVED, PI_SUPPLIED, ASSUMED_UNDER_M4, DERIVED_FROM_CHARGE, DERIVED_FROM_BOUND_INPUTS, NOT_OBSERVABLE)
NOT_CONTRADICTED_LOWER_BOUND = "NOT_CONTRADICTED_LOWER_BOUND"
PASS, BREACH, INDETERMINATE = "PASS", "BREACH", "INDETERMINATE"
UNAVAILABLE = "UNAVAILABLE"

# The PI authority, pinned exactly (R6-3): D6-Q-OBS B, its cost-read and window follow-ups, the recorder clarification
# of the read schedule, and operator A. They permit this synthetic rehearsal's limited path only.
ACCEPTANCE_AUTHORITY = (
    ("requests/20261026-0803_PI_D6_Q_OBS_limited_synthetic_closure_B_FINAL.md",
     "cc568538dd6b224e5258b672467b7dfc86330dba82c795240225c14533523cda"),
    ("requests/20261026-0810_PI_D6_B_followups_cost_read_and_launch_window_FINAL.md",
     "475117cb2efaf058114d711010672a99ab6de9a2dd072ccfdaa13de4cb5f4951"),
    ("requests/20261026-0850_PI_D6_B_followups_RECORDER_CLARIFICATION.md",
     "cc6343a984f43035117ebac925907c72d814bb2113d741e853be28fbd7cb2749"))
OPERATOR_ROLE = "codex_integrator_sole"
OPERATOR_AUTHORITY = ("requests/20261026-0850_PI_D6_rehearsal_operator_A_FINAL.md",
                      "3ad4cc060f21ee75b980fce2f8501de4f95150174a1b5122ebb5ce740aa04c2b")
REACHABILITY = "M30_WITHIN_1H_FROM_L1_THROUGH_STOP_AND_FIRST_COST_READ"   # PI_SUPPLIED; never software-verified

CLOSURE_SCHEMA = "cxr_audit.rehearsal_limited_closure/1"
POST_CLOSURE_SCHEMA = "cxr_audit.rehearsal_post_closure_read/1"
COMPLETION_SCHEMA = "cxr_audit.rehearsal_limited_completion/1"
PI_READ_SCHEMA = "cxr_audit.rehearsal_pi_cost_read/1"
CAPTURE_SCHEMA = "cxr_audit.rehearsal_capture_receipt/1"
READ_SCOPE = "APP_LEVEL_DASHBOARD"
CURRENCY = "USD"
# The required reads (R6-3, REV6.1 as accepted): read 1 closes each fit; one later first-fit read is the fresh read
# bound to the second fit's credit entry. Every other read is a supplemental observation, never renumbering them.
CLOSING, PRE_FIT2_CREDIT, SUPPLEMENTAL = "closing", "pre_fit2_credit", "supplemental"
COST_ITEMS = ("compute", "egress", "retention", "other_fees")        # each held to the envelope's ``<item>_usd``
RETENTION_ITEMS = ("undelivered_result", "nondelivering_result", "input_payload", "mounted_source", "image_load",
                   "logs_and_app_record", "provider_buffers", "egress")
UNCONDITIONAL_GAPS = ("aggregate_billed_seconds", "attempt_billed_seconds", "attempt_census", "attempt_times",
                      "billing_end_utc", "charges_outside_app_scope", "cost_completeness", "seconds_scope_300_held",
                      "stop_to_billing_end_s", *(f"retention_{item}" for item in RETENTION_ITEMS))
ITEMIZATION_GAPS = ("item_conformance", "items_usd")                  # NOT_OBSERVABLE when a read is not itemized
RESIDUAL_RISKS = (
    "attempts or billing may exist that were not observed",
    "charges may appear after any read; they are covered only up to the carried liability, not capped by the provider",
    "retained objects may persist and accrue charges after the stop; stopped is not deleted",
    "charges outside the App's scope (workspace storage, images, volumes, builds) are neither observed nor excluded",
    "a displayed amount is known only to its displayed unit",
    "the 300-second scope was assumed before launch and never measured",
    "the M-4 assumptions were not verified",
    "same-machine journal and ledger loss is a common-mode risk",
    ("US$5 is an accounting limit, not a provider-enforced ceiling; the US$0 cash limit is a PI-attested account setting "
     "that software does not verify"))
NOT_RESOLVED = ("provider_attempt_history", "billed_seconds", "retention_deletion", "late_charges",
                "charges_outside_app_scope")

# Fixed, finite bounds (R6-5): checked while streaming, before anything past them is kept.
CAPTURE_LINE_MAX = 1024
CAPTURE_COUNT_MAX = 512
CAPTURE_TOTAL_MAX = CAPTURE_LINE_MAX * CAPTURE_COUNT_MAX
READ_RECORD_MAX = 4096
READS_MAX = 64
QUOTIENT_PLACES = Decimal("0.000001")
CAPTURE_FIELDS = frozenset({"schema", "run_id", "fit", "j0_sha256", "seq", "name", "sha256", "bytes", "utc_s", "prev"})
PI_READ_FIELDS = frozenset({"schema", "run_id", "fit", "app_id", "read_index", "purpose", "read_utc", "recorded_utc",
                            "scope", "currency", "display_unit_usd", "total_usd", "items", "source", "credit_entry",
                            "completeness"})
_HEX64 = re.compile(r"[0-9a-f]{64}")
_ENTRY = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}(/[A-Za-z0-9][A-Za-z0-9_.-]{0,127})?")
_PI_FILE = re.compile(r"requests/[0-9]{8}-[0-9]{4}_[A-Za-z0-9_.-]{1,200}\.md")
_LABEL_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")


def _hex64(value: Any) -> bool:
    return type(value) is str and _HEX64.fullmatch(value) is not None


def _plain(value: Decimal | None) -> str | None:
    return None if value is None else format(value, "f")


def _exact(operation):
    with localcontext() as context:
        context.prec = 60
        context.rounding = ROUND_CEILING
        return operation()


def _ref(pair: tuple[str, str]) -> dict:
    return {"path": pair[0], "sha256": pair[1]}


def acceptance_authority() -> list[dict]:
    return [_ref(pair) for pair in ACCEPTANCE_AUTHORITY]


def operator_binding() -> dict:
    """The operator by role only (PI FINAL operator A): no credential, token or account field exists here."""
    return {"role": OPERATOR_ROLE, "authority": _ref(OPERATOR_AUTHORITY)}


def pi_file_ref(value: Any) -> bool:
    """A reference to one PI or desk file under ``requests/``: its path and SHA-256, nothing else."""
    return (type(value) is dict and set(value) == {"path", "sha256"} and type(value["path"]) is str
            and _PI_FILE.fullmatch(value["path"]) is not None and ".." not in value["path"] and _hex64(value["sha256"]))


# ---- the window and the bound inputs (R6-3, R6-4, C-3, C-5) ----

@dataclass(frozen=True)
class PiWindow:
    """A PI-confirmed reachable launch window for one fit, as the checked window boundary read it. ``reachability`` is
    the PI's own statement (Q-B2), never software-verified presence."""
    run_id: str
    fit: str
    start_utc: str
    end_utc: str
    confirmed_utc: str
    reachability: str


def window_check(window: Any, *, run_id: str, fit: str, at_s: int, horizon_s: int) -> dict:
    """start <= at, at + H <= end and the confirmation no later than at, for the L1 time and again for the actual
    submission time (R6-4, C-5). The window bounds the launch only; it sets no deadline for the PI's first cost read
    (N-1), and these inequalities do not show the PI's reachability, which is the PI's own statement."""
    refuse_unless(type(window) is PiWindow and all(type(value) is str for value in (
        window.run_id, window.fit, window.start_utc, window.end_utc, window.confirmed_utc, window.reachability)),
        "boundary_invalid", "the window boundary returned another type")
    refuse_unless((window.run_id, window.fit) == (run_id, fit) and window.reachability == REACHABILITY,
                  "window_unbound", "the window is another fit's or does not state the PI's reachability")
    start, end = utc_seconds(window.start_utc, "window start"), utc_seconds(window.end_utc, "window end")
    confirmed = utc_seconds(window.confirmed_utc, "window confirmed")
    refuse_unless(type(at_s) is int and type(horizon_s) is int and horizon_s > 0, "term_invalid",
                  "the checked time and H must be integer seconds")
    refuse_unless(confirmed <= at_s, "window_not_confirmed", "the window was not confirmed by the checked time")
    refuse_unless(start <= at_s, "window_not_open", "the checked time lies before the window opens")
    refuse_unless(at_s + horizon_s <= end, "window_too_short", "the checked time + H lies after the window closes")
    return {"start_utc": window.start_utc, "end_utc": window.end_utc, "confirmed_utc": window.confirmed_utc,
            "reachability": window.reachability}


@dataclass(frozen=True)
class Allocation:
    """The one authorized ordered two-fit allocation, as the checked allocation boundary read it (R6-2)."""
    allocation_id: str
    run_id: str
    fits: tuple[str, ...]
    m5_sha256: str


def allocation_check(allocation: Any, *, run_id: str, fit: str, liabilities: Mapping[str, Decimal],
                     new_usd: Decimal) -> dict:
    """US$5 belongs to the allocation, never to a run ID: the allocation binds exactly one run and its ordered fits, so
    a new run ID, a reset or a retry creates no spending authority. The fit must be the next in order, the earlier
    fits' carried liabilities plus this envelope stay within US$5, and the envelope within US$2.50."""
    refuse_unless(type(allocation) is Allocation and type(allocation.allocation_id) is str
                  and _LABEL_ID.fullmatch(allocation.allocation_id) is not None and type(allocation.run_id) is str
                  and type(allocation.fits) is tuple and _hex64(allocation.m5_sha256), "boundary_invalid",
                  "the allocation boundary returned another type")
    refuse_unless(allocation.run_id == run_id and allocation.fits == FITS, "allocation_unbound",
                  "the allocation does not bind this run and the ordered fits")
    refuse_unless(fit in FITS and list(liabilities) == list(FITS[:FITS.index(fit)]), "allocation_order",
                  "the fit is not the allocation's next fit after exactly the earlier ones")
    values = [_money(value) for value in liabilities.values()]
    total = _exact(lambda: sum(values, Decimal(0)) + _money(new_usd))
    refuse_unless(new_usd <= FIT_USD_CAP, "fit_usd_cap", "the fit's envelope exceeds US$2.50")
    refuse_unless(total <= USD_CEILING, "usd_ceiling", "the allocation's liabilities and this envelope exceed US$5.00")
    return {"allocation_id": allocation.allocation_id, "m5_sha256": allocation.m5_sha256,
            "allocation_total_usd": _plain(total)}


def _money(value: Any) -> Decimal:
    refuse_unless(type(value) is Decimal and value.is_finite() and value >= 0, "money_invalid",
                  "an amount is not a finite, nonnegative Decimal")
    return value


@dataclass(frozen=True)
class AccountingTail:
    """The complete committed ledger view from the independently bound accounting boundary (R6-2), with the fresh PI
    credit entry it was read with and that entry's attestation of the account's US$0 cash limit and credits-only rule
    (C-3): the canonical committed and in-flight totals, the liability the committed total already holds for each fit
    of the allocation, the credits remaining, and when the PI made the attestation. ``complete`` must be exactly True;
    nothing supplies one by default."""
    committed_usd: str
    in_flight_usd: str
    represented_usd: Mapping[str, str]
    credits_remaining_usd: str
    credit_entry: Mapping[str, str]
    cash_limit_usd: str
    credits_only: bool
    attested_utc: str
    complete: bool


def _tail_ok(tail: Any) -> bool:
    return (type(tail) is AccountingTail and tail.complete is True and isinstance(tail.represented_usd, Mapping)
            and isinstance(tail.credit_entry, Mapping) and pi_file_ref(dict(tail.credit_entry)))


def cash_attestation(tail: Any, *, at_s: int) -> dict:
    """C-3: before each fit's L1, the pinned PI credit entry attests a US$0 cash limit (exactly zero) and credits only,
    no later than ``at_s`` and no more than FRESHNESS_S before it. Software validates the PI's input only; whether the
    account setting is US$0 stays unverified by software."""
    refuse_unless(_tail_ok(tail), "accounting_incomplete", "no complete, acknowledged accounting view is bound")
    try:
        cash, attested = decimal_term(tail.cash_limit_usd, "cash limit"), utc_seconds(tail.attested_utc, "attested")
    except RehearsalRefusal:
        raise RehearsalRefusal("cash_limit_unattested", "the cash-limit attestation is malformed") from None
    refuse_unless(cash == 0 and tail.credits_only is True and attested <= at_s and at_s - attested <= FRESHNESS_S,
                  "cash_limit_unattested", "no fresh PI attestation of a US$0 cash limit and credits only")
    return {"attested_usd": tail.cash_limit_usd, "credits_only": True, "attested_utc": tail.attested_utc,
            "source": dict(tail.credit_entry), "software_account_setting_verification": UNAVAILABLE}


@dataclass(frozen=True)
class GuardPolicy:
    cap_usd: Decimal
    safety_factor: Decimal
    storage_reserve_usd: Decimal


def guard_policy(cloud_cfg: Mapping[str, Any]) -> GuardPolicy:
    """The project guard's cap, 1.5 factor and US$10 reserve from the pinned cloud configuration, each loaded number
    converted through its shortest decimal representation, as for the configured rate."""
    budget = cloud_cfg["budget"]

    def shortest(value: Any, name: str) -> Decimal:
        refuse_unless(type(value) in (int, float) and math.isfinite(value) and value >= 0, "policy_invalid",
                      f"the configured {name} must be finite and nonnegative")
        return Decimal(repr(value))

    policy = GuardPolicy(shortest(budget["cap_usd"], "cap"), shortest(budget["safety_factor"], "factor"),
                         shortest(budget["storage_reserve_usd"], "reserve"))
    refuse_unless(policy.cap_usd > 0 and policy.safety_factor >= 1 and budget.get("credits_only") is True,
                  "policy_invalid", "the guard needs a positive cap, a factor of at least 1 and the credits-only rule")
    return policy


def effective_view(tail: Any, liabilities: Mapping[str, Decimal]) -> dict:
    """committed + sum(max(0, L_f - represented_f)) over exactly these fits; the same excess is added to the in-flight
    total the credit guard multiplies. Missing, damaged, partial or unacknowledged accounting holds (R6-2). A fresh
    balance may already reflect part of a retained liability; nothing is discounted for that overlap (N-3)."""
    refuse_unless(_tail_ok(tail), "accounting_incomplete", "no complete, acknowledged accounting view is bound")
    try:
        committed = decimal_term(tail.committed_usd, "committed")
        in_flight = decimal_term(tail.in_flight_usd, "in flight")
        credits = decimal_term(tail.credits_remaining_usd, "credits")
        represented = {fit: decimal_term(value, "represented") for fit, value in tail.represented_usd.items()}
    except RehearsalRefusal:
        raise RehearsalRefusal("accounting_incomplete", "the accounting view is not exact decimals") from None
    refuse_unless(set(liabilities) <= set(represented) and set(represented) <= set(FITS), "accounting_incomplete",
                  "the accounting view does not state what it represents for every carried liability")
    excess = _exact(lambda: sum((max(Decimal(0), _money(value) - represented[fit])
                                 for fit, value in liabilities.items()), Decimal(0)))
    return {"committed_usd": committed + excess, "in_flight_usd": in_flight + excess, "credits_usd": credits,
            "excess_usd": excess}


def guard(view: Mapping[str, Decimal], policy: GuardPolicy, *, new_usd: Decimal) -> dict:
    """The project guard on the effective view, exactly: cap - committed - reserve - 1.5 E >= 0 and credits - reserve -
    1.5 in-flight - 1.5 E >= 0. No float tolerance applies. A refusal here is conservative accounting, not proof that
    actual spending breached a bound."""
    refuse_unless(type(policy) is GuardPolicy, "policy_invalid", "the guard policy is not the pinned policy")
    guarded = _exact(lambda: _money(new_usd) * policy.safety_factor)
    cap_room = _exact(lambda: policy.cap_usd - view["committed_usd"] - policy.storage_reserve_usd - guarded)
    credit_room = _exact(lambda: view["credits_usd"] - policy.storage_reserve_usd
                         - view["in_flight_usd"] * policy.safety_factor - guarded)
    refuse_unless(cap_room >= 0 and credit_room >= 0, "budget_guard",
                  "the effective view leaves no headroom under the cap or the credits remaining")
    return {"guarded_usd": _plain(guarded), "cap_headroom_usd": _plain(cap_room),
            "credit_headroom_usd": _plain(credit_room), "excess_usd": _plain(view["excess_usd"])}


TAIL_ATTESTED = ("credit_entry", "cash_limit_usd", "credits_only", "attested_utc")


def tail_record(tail: Any) -> dict:
    """The complete accounting view as its exact strings: the guard basis an admission records (R6-S7)."""
    refuse_unless(_tail_ok(tail), "accounting_incomplete", "no complete, acknowledged accounting view is bound")
    return {"committed_usd": tail.committed_usd, "in_flight_usd": tail.in_flight_usd,
            "represented_usd": dict(sorted(tail.represented_usd.items())),
            "credits_remaining_usd": tail.credits_remaining_usd, "credit_entry": dict(tail.credit_entry),
            "cash_limit_usd": tail.cash_limit_usd, "credits_only": tail.credits_only, "attested_utc": tail.attested_utc}


def reserved_view_check(tail: Any, basis: Mapping[str, Any], *, fit: str, projected_usd: str) -> None:
    """R6-S7, at use after a durable L1, in the generated model: the current view is the admitted pre-reservation basis
    plus exactly this fit's acknowledged reservation P. Committed and in-flight each grow by P, this fit is represented
    at P, and nothing else changed. The guard was decided on the basis with this envelope, so the reservation is never
    counted a second time. Another reservation, a reset, a changed balance, this fit missing or reserved twice refuses
    (``guard_basis_changed``). This models the boundary only: the physical reservation writer that decides the guard
    atomically with the durable L1 acknowledgement and pins the admitting record is unavailable here."""
    current = tail_record(tail)
    try:
        p = decimal_term(projected_usd, "projected")

        def amount(record: Mapping[str, Any], key: str) -> Decimal:
            return decimal_term(record[key], key)

        before, after = basis["represented_usd"], current["represented_usd"]
        same = (fit not in before and set(after) == {*before, fit}
                and all(amount(after, name) == amount(before, name) for name in before) and amount(after, fit) == p
                and amount(current, "committed_usd") == amount(basis, "committed_usd") + p
                and amount(current, "in_flight_usd") == amount(basis, "in_flight_usd") + p
                and amount(current, "credits_remaining_usd") == amount(basis, "credits_remaining_usd")
                and all(current[key] == basis[key] for key in TAIL_ATTESTED))
    except (RehearsalRefusal, KeyError, TypeError, AttributeError):
        same = False
    refuse_unless(same, "guard_basis_changed",
                  "the accounting view is not the admitted basis plus exactly this fit's reservation")


# ---- the PI cost reads (R6-2, R6-3, C-1, N-5) ----

@dataclass(frozen=True)
class PiRead:
    """One accepted PI read: the displayed total and items in the displayed unit (``None``: no supported unit)."""
    sha256: str
    read_index: int
    purpose: str
    read_utc: str
    recorded_utc: str
    total: Decimal
    unit: Decimal | None
    items: Mapping[str, Decimal] | None
    credit_entry: Mapping[str, str] | None

    @property
    def read_s(self) -> int:
        return utc_seconds(self.read_utc, "read")

    @property
    def recorded_s(self) -> int:
        return utc_seconds(self.recorded_utc, "recorded")

    @property
    def upper(self) -> Decimal | None:
        """v + u: the most this read can mean; ``None`` when no unit bounds it."""
        return None if self.unit is None else self.total + self.unit

    def ref(self) -> dict:
        return {"sha256": self.sha256, "read_index": self.read_index, "purpose": self.purpose,
                "read_utc": self.read_utc, "recorded_utc": self.recorded_utc,
                "credit_entry": None if self.credit_entry is None else dict(self.credit_entry)}


def display_unit(value: Any) -> Decimal | None:
    """The PI-supplied display unit u (R6-S6): ``None`` (no supported unit, INDETERMINATE throughout) or a strictly
    positive power of ten written exactly, such as ``"0.01"``, ``"1"`` or ``"10"``. Zero, a negative, another step or
    another spelling of the unit is no displayed precision and refuses (``display_unit_invalid``): exact
    zero-uncertainty arithmetic never reaches a PI_SUPPLIED read, and no point value or step is taken for measured
    precision."""
    if value is None:
        return None
    try:
        unit = decimal_term(value, "unit")
    except RehearsalRefusal:
        raise RehearsalRefusal("display_unit_invalid", "the display unit is not a decimal string") from None
    shape = unit.normalize()
    refuse_unless(unit > 0 and shape.as_tuple().digits == (1,) and format(shape, "f") == value,
                  "display_unit_invalid", "the display unit is not a strictly positive power of ten written exactly")
    return unit


def _displayed(value: Any, unit: Decimal | None, name: str) -> Decimal:
    """A displayed amount exactly as displayed: a decimal string with no more places than its unit shows."""
    amount = decimal_term(value, name)
    refuse_unless(unit is None or amount % unit == 0, "cost_read_invalid",
                  "a displayed amount has more decimal places than its displayed unit")
    return amount


def read_pi_reads(raws: Any, pins: Any, *, run_id: str, fit: str, app_id: str) -> tuple[PiRead, ...]:
    """The complete accepted read set of one fit, exactly as the PI desk recorded it and each equal to its expected
    integrator-supplied pin (N-5), in index order 1..n with no gap and no bound below n except READS_MAX. Read 1 is the
    closing read. For the first fit exactly one later read may be the fresh read naming the PI credit entry the second
    fit's guard consumes; the second fit's reads never do. Every other read is supplemental: kept, never discarded and
    never renumbering a required read. A read's PI-stated time precedes the desk's record time, and neither goes back."""
    refuse_unless(type(raws) is tuple and len(raws) <= READS_MAX and all(type(raw) is bytes for raw in raws),
                  "boundary_invalid", "the read set is not a bounded tuple of exact bytes")
    refuse_unless(type(pins) is tuple and len(pins) == len(raws)
                  and all(pin == sha256_hex(raw) for pin, raw in zip(pins, raws)), "cost_read_unpinned",
                  "a read is not the exact record its expected pin names")
    reads, previous, credit = [], None, 0
    for index, raw in enumerate(raws, 1):
        try:
            doc = parse_strict(raw, limit=READ_RECORD_MAX, canonical=True)
        except RehearsalRefusal:
            raise RehearsalRefusal("cost_read_invalid", "a cost read is not one canonical record") from None
        refuse_unless(type(doc) is dict and set(doc) == PI_READ_FIELDS and doc["schema"] == PI_READ_SCHEMA
                      and doc["scope"] == READ_SCOPE and doc["currency"] == CURRENCY and doc["completeness"] is None
                      and pi_file_ref(doc["source"]), "cost_read_invalid", "a cost read is not an exact PI read record")
        refuse_unless((doc["run_id"], doc["fit"], doc["app_id"]) == (run_id, fit, app_id), "cost_read_unbound",
                      "a cost read names another run, fit or App")
        refuse_unless(type(doc["read_index"]) is int and doc["read_index"] == index, "cost_read_invalid",
                      "the reads are not numbered 1..n in order")
        read_s, recorded_s = utc_seconds(doc["read_utc"], "read"), utc_seconds(doc["recorded_utc"], "recorded")
        refuse_unless(read_s <= recorded_s and (previous is None or (read_s >= previous[0] and recorded_s >= previous[1])),
                      "cost_timing", "a read is recorded before it was taken, or the reads go back in time")
        previous = (read_s, recorded_s)
        unit = display_unit(doc["display_unit_usd"])
        total = _displayed(doc["total_usd"], unit, "total_usd")
        items = doc["items"]
        if items is not None:
            refuse_unless(type(items) is dict and items, "cost_read_invalid", "itemized charges are a non-empty object")
            refuse_unless(set(items) <= set(COST_ITEMS), "cost_item_unmapped", "a charged item has no admitted bound")
            items = {name: _displayed(value, unit, f"item {name}") for name, value in sorted(items.items())}
            slack = None if unit is None else unit * (len(items) + 1)
            refuse_unless(slack is None or abs(_exact(lambda values=items: sum(values.values(), Decimal(0))) - total)
                          <= slack, "cost_read_invalid", "the displayed items do not agree with the displayed total")
        purpose, entry = doc["purpose"], doc["credit_entry"]
        expected = CLOSING if index == 1 else (doc["purpose"] if doc["purpose"] in (PRE_FIT2_CREDIT, SUPPLEMENTAL)
                                               else None)
        refuse_unless(purpose == expected and (purpose != PRE_FIT2_CREDIT or fit == FITS[0])
                      and (entry is not None) == (purpose == PRE_FIT2_CREDIT)
                      and (entry is None or pi_file_ref(entry)), "cost_read_invalid",
                      "read 1 closes; only a later first-fit read is the fresh read naming the credit entry")
        credit += purpose == PRE_FIT2_CREDIT
        refuse_unless(credit <= 1, "cost_read_invalid", "more than one read is the fresh pre-fit-2 read")
        reads.append(PiRead(sha256_hex(raw), index, purpose, doc["read_utc"], doc["recorded_utc"], total, unit, items,
                            entry))
    return tuple(reads)


def _versus(value: Decimal, unit: Decimal | None, bound: Decimal) -> str:
    if unit is None:
        return INDETERMINATE
    if value + unit <= bound:
        return PASS
    return BREACH if max(Decimal(0), value - unit) > bound else INDETERMINATE


def money_check(read: PiRead, envelope: Envelope, rounding_usd: Decimal) -> tuple[str, str | None]:
    """The three-valued checks of one read (R6-1, C-1): the total against E_f and US$2.50 and every itemized component
    against its exact bound (compute with the admitted rounding). A confirmed breach returns its code; all PASS is
    PASS; anything else is INDETERMINATE and holds until a genuine adequate observation."""
    checks = [(_versus(read.total, read.unit, envelope.total_usd), "envelope_breach"),
              (_versus(read.total, read.unit, FIT_USD_CAP), "fit_usd_cap")]
    for name, value in (read.items or {}).items():
        bound = getattr(envelope, f"{name}_usd") + (rounding_usd if name == "compute" else 0)
        checks.append((_versus(value, read.unit, bound), "envelope_breach"))
    breach = next((code for status, code in checks if status == BREACH), None)
    if breach is not None:
        return BREACH, breach
    return (PASS, None) if all(status == PASS for status, _ in checks) else (INDETERMINATE, None)


def charge_quotient(read: PiRead, rate_usd_per_s: Decimal) -> dict:
    """DERIVED_FROM_CHARGE, diagnostic only (R6-1, C-1): the displayed charge's interval divided by the admitted rate,
    the lower end rounded down and the upper end up to six places (no upper end without a unit). The numerator is the
    compute item when there is one, otherwise the total; an App total includes non-compute charges and a rounded charge
    can exceed its time, so the interval proves no elapsed or billed seconds and no deletion."""
    if read.items is None:
        numerator, value = "total_unitemized", read.total
    elif "compute" in read.items:
        numerator, value = "compute_item", read.items["compute"]
    else:
        numerator, value = "total_itemized_without_compute", read.total
    refuse_unless(type(rate_usd_per_s) is Decimal and rate_usd_per_s.is_finite() and rate_usd_per_s > 0,
                  "rate_invalid", "the admitted rate must be a positive Decimal")
    unit = read.unit

    def seconds(amount: Decimal, rounding: str) -> str:
        return _plain(_exact(lambda: (amount / rate_usd_per_s).quantize(QUOTIENT_PLACES, rounding=rounding)))

    low = seconds(max(Decimal(0), value - unit), ROUND_FLOOR) if unit is not None else None
    high = seconds(value + unit, ROUND_CEILING) if unit is not None else None
    return {"numerator": numerator, "numerator_displayed_usd": _plain(value), "display_unit_usd": _plain(unit),
            "rate_usd_per_s": _plain(rate_usd_per_s), "units": "seconds",
            "rounding": "lower floor and upper ceiling to 0.000001", "seconds_interval": [low, high],
            "proves_billed_seconds": False}


def reservation(envelope_total_usd: Decimal) -> Decimal:
    """R_f: the admitted E_f rounded up to the ledger's 4 decimal places, never replaced by US$2.50 or a later rate."""
    return Decimal(ledger_reservation(envelope_total_usd))


def liability(envelope_total_usd: Decimal, reads: Sequence[PiRead]) -> Decimal | None:
    """L_f = max(R_f, v + u of every accepted read). A zero, missing or lower read never lowers it; a read with no unit
    leaves it unbounded (``None``), which holds every advancement."""
    uppers = [read.upper for read in reads]
    return None if None in uppers else max([reservation(envelope_total_usd), *uppers])


# ---- the observed attempts (R6-5) ----

def observed_attempts(marker_lines: Sequence[str], delivering: Mapping[str, Any] | None, *, run_id: str, fit: str,
                      n_total: int) -> dict:
    """Every observed marker, deduplicated by its attempt identity (the task ID): an identical repeat counts once, and
    two different observations of one task ID, or one nonce under two task IDs, hold (``attempt_conflict``). A marker
    that does not parse holds too: it stays diagnostic, never a provider gap. The count is a lower bound, never a
    census; a lower bound above the assumed N is a contradiction and terminal."""
    observations = []
    try:
        observations = [parse_marker_line(line, run_id=run_id, fit=fit) for line in marker_lines]
        if delivering is not None:
            observations.append(check_marker(dict(delivering), run_id=run_id, fit=fit))
    except RehearsalRefusal:
        raise RehearsalRefusal("attempts_unresolved", "an observed marker is malformed or names another run") from None
    by_task: dict[str, bytes] = {}
    by_nonce: dict[str, str] = {}
    for marker in observations:
        raw, task, nonce = canonical_bytes(marker, newline=False), marker["task_id"], marker["nonce"]
        refuse_unless(by_task.get(task, raw) == raw and by_nonce.get(nonce, task) == task, "attempt_conflict",
                      "two observations of one attempt identity disagree")
        by_task[task], by_nonce[nonce] = raw, task
    refuse_unless(len(by_task) <= n_total, "provider_terms_contradicted",
                  "more distinct attempts were observed than the assumed N")
    markers = {marker["task_id"]: marker for marker in observations}
    return {"markers": [dict(markers[task]) for task in sorted(markers)], "lower_bound": len(by_task)}


# ---- the capture chain (R6-5) ----

@dataclass(frozen=True)
class ChainedReceipt:
    seq: int
    name: str
    sha256: str
    bytes: int
    utc_s: int


def domain_root(run_id: str, fit: str, j0_sha256: str) -> str:
    """The ``prev`` of receipt 0: the fit's capture domain, rooted in its run, fit and J0."""
    return sha256_hex(b"cxr-capture-domain/1\x00" + run_id.encode() + b"\x00" + fit.encode() + b"\x00"
                      + j0_sha256.encode())


def receipt_line(*, run_id: str, fit: str, j0_sha256: str, seq: int, name: str, raw: bytes, utc_s: int,
                 prev: str) -> bytes:
    """One receipt as a trusted collector would append it at capture time; generated controls use it."""
    return canonical_bytes({"schema": CAPTURE_SCHEMA, "run_id": run_id, "fit": fit, "j0_sha256": j0_sha256,
                            "seq": seq, "name": name, "sha256": sha256_hex(raw), "bytes": len(raw), "utc_s": utc_s,
                            "prev": prev}, newline=True)


@dataclass(frozen=True)
class CaptureChain:
    """One fit's capture log as read (R6-S5): the receipts of its longest validated prefix, in order, and the first
    fault after that prefix. ``fault`` is ``None`` only when the whole log was read and every line validated; a fault
    is sticky and the log is never read past it."""
    receipts: Mapping[str, ChainedReceipt]
    fault: str | None


def read_capture_chain(chunks: Any, *, run_id: str, fit: str, j0_sha256: str, j0_name: str) -> CaptureChain:
    """Stream one fit's capture log: each line at most CAPTURE_LINE_MAX bytes, at most CAPTURE_COUNT_MAX lines and
    CAPTURE_TOTAL_MAX bytes, each canonical JSON with no duplicate key, sequence 0, 1, ... and each ``prev`` the SHA-256
    of the line before (the domain root for receipt 0, which is J0's own). Capture times never decrease and no entry is
    captured twice.

    Reading stops at the first fault, before anything past it is kept: a line that is not the next valid link
    (``capture_unbound``), a line, count or byte bound (``capture_log_too_large``), a chunk that is not bytes
    (``boundary_invalid``), a read that fails (``boundary_failed``) or a partial last line (``capture_partial``). The
    receipts before the fault are returned with it. Nothing after a fault is accepted, skipped over, repaired or
    resynchronized, even a line that would link to the last valid one. The byte bound is checked before a chunk is
    joined to the pending bytes, so one in-limit chunk is held transiently up to CAPTURE_TOTAL_MAX bytes before its
    lines are split; CAPTURE_LINE_MAX bounds a kept line, not that transient."""
    receipts: dict[str, ChainedReceipt] = {}
    pending, total, prev, last = b"", 0, domain_root(run_id, fit, j0_sha256), 0

    def held(fault: str | None) -> CaptureChain:
        return CaptureChain(MappingProxyType(dict(receipts)), fault)

    try:
        iterator = iter(chunks)
    except Exception:  # noqa: BLE001 - a log that cannot be iterated grants nothing; its text is never echoed
        return held("boundary_failed")
    while True:
        try:
            chunk = next(iterator)
        except StopIteration:
            break
        except Exception:  # noqa: BLE001 - as above
            return held("boundary_failed")
        if type(chunk) is not bytes:
            return held("boundary_invalid")
        total += len(chunk)
        if total > CAPTURE_TOTAL_MAX:
            return held("capture_log_too_large")
        pending += chunk
        while (cut := pending.find(b"\n")) >= 0:
            line, pending = pending[:cut + 1], pending[cut + 1:]
            if len(line) > CAPTURE_LINE_MAX or len(receipts) >= CAPTURE_COUNT_MAX:
                return held("capture_log_too_large")
            try:
                receipt = _receipt(line, len(receipts), prev, last, run_id=run_id, fit=fit, j0_sha256=j0_sha256,
                                   j0_name=j0_name)
            except RehearsalRefusal as exc:
                return held(exc.reason)
            if receipt.name in receipts:                           # an entry captured twice
                return held("capture_unbound")
            receipts[receipt.name], prev, last = receipt, sha256_hex(line), receipt.utc_s
        if len(pending) > CAPTURE_LINE_MAX:
            return held("capture_log_too_large")
    return held(None if pending == b"" else "capture_partial")


def _receipt(line: bytes, seq: int, prev: str, last: int, *, run_id: str, fit: str, j0_sha256: str,
             j0_name: str) -> ChainedReceipt:
    try:
        doc = parse_strict(line, limit=CAPTURE_LINE_MAX, canonical=True)
    except RehearsalRefusal:
        raise RehearsalRefusal("capture_unbound", "a receipt line is not one canonical record") from None
    ok = (type(doc) is dict and set(doc) == CAPTURE_FIELDS and doc["schema"] == CAPTURE_SCHEMA
          and (doc["run_id"], doc["fit"], doc["j0_sha256"]) == (run_id, fit, j0_sha256)
          and type(doc["seq"]) is int and doc["seq"] == seq and type(doc["name"]) is str
          and _ENTRY.fullmatch(doc["name"]) is not None and _hex64(doc["sha256"]) and type(doc["bytes"]) is int
          and 0 <= doc["bytes"] <= PER_FIT_BYTES and type(doc["utc_s"]) is int and doc["utc_s"] >= last
          and doc["prev"] == prev and (seq > 0 or (doc["name"] == j0_name and doc["sha256"] == j0_sha256)))
    refuse_unless(ok, "capture_unbound", "a receipt is not the next link of this fit's capture domain")
    return ChainedReceipt(seq, doc["name"], doc["sha256"], doc["bytes"], doc["utc_s"])


# ---- the records ----

def _labels(itemized: bool) -> dict[str, str]:
    labels = {"stop_reached": OBSERVED, "attempt_markers": OBSERVED,
              "attempt_count_lower_bound": DERIVED_FROM_BOUND_INPUTS, "n_total_assumed": ASSUMED_UNDER_M4,
              "n_total_status": DERIVED_FROM_BOUND_INPUTS, "x_f_assumed_s": ASSUMED_UNDER_M4,
              "displayed_total_usd": PI_SUPPLIED, "display_unit_usd": PI_SUPPLIED,
              "total_interval_usd": DERIVED_FROM_BOUND_INPUTS, "money_check": DERIVED_FROM_BOUND_INPUTS,
              "envelope_total_usd": DERIVED_FROM_BOUND_INPUTS, "reservation_usd": DERIVED_FROM_BOUND_INPUTS,
              "liability_usd": DERIVED_FROM_BOUND_INPUTS, "charge_quotient": DERIVED_FROM_CHARGE,
              "items_usd": PI_SUPPLIED if itemized else NOT_OBSERVABLE,
              "item_conformance": DERIVED_FROM_BOUND_INPUTS if itemized else NOT_OBSERVABLE}
    return {**labels, **dict.fromkeys(UNCONDITIONAL_GAPS, NOT_OBSERVABLE)}


def check_provenance(claims: Mapping[str, Any], provenance: Mapping[str, str]) -> list[str]:
    """Every claim has exactly one label from the fixed set; a NOT_OBSERVABLE claim is exactly null and every other
    claim is not. Returns the gaps (the NOT_OBSERVABLE claims), sorted."""
    refuse_unless(set(claims) == set(provenance) and all(label in LABELS for label in provenance.values())
                  and all((claims[name] is None) == (label == NOT_OBSERVABLE) for name, label in provenance.items()),
                  "unobservable_field_filled", "a claim and its provenance label disagree")
    return sorted(name for name, label in provenance.items() if label == NOT_OBSERVABLE)


def closure_record(*, run_id: str, fit: str, j0_sha256: str, j6_sha256: str, j8_sha256: str, streams: list[dict],
                   attempts: Mapping[str, Any], n_total: int, x_f_s: int, read: PiRead, envelope: Envelope,
                   rounding_usd: Decimal, terms_basis: Mapping[str, Any], utc: str) -> dict:
    """J12L from validated inputs only: the closing read PASSing every monetary bound, the observed attempts, the
    carried liability and the fixed gaps, labels and residual risks."""
    refuse_unless(read.read_index == 1 and read.purpose == CLOSING, "cost_read_invalid",
                  "only the first post-stop read closes a fit")
    status, code = money_check(read, envelope, rounding_usd)
    refuse_unless(status != BREACH, code or "envelope_breach", "the closing read confirms a monetary breach")
    refuse_unless(status == PASS, "cost_indeterminate", "the closing read cannot show it is within every bound: held")
    itemized = read.items is not None
    claims = {"stop_reached": True, "attempt_markers": list(attempts["markers"]),
              "attempt_count_lower_bound": attempts["lower_bound"], "n_total_assumed": n_total,
              "n_total_status": NOT_CONTRADICTED_LOWER_BOUND, "x_f_assumed_s": x_f_s,
              "displayed_total_usd": _plain(read.total), "display_unit_usd": _plain(read.unit),
              "total_interval_usd": [_plain(max(Decimal(0), read.total - read.unit)), _plain(read.upper)],
              "money_check": PASS, "envelope_total_usd": _plain(envelope.total_usd),
              "reservation_usd": _plain(reservation(envelope.total_usd)),
              "liability_usd": _plain(liability(envelope.total_usd, [read])),
              "charge_quotient": charge_quotient(read, envelope.rate_usd_per_s),
              "items_usd": {name: _plain(value) for name, value in read.items.items()} if itemized else None,
              "item_conformance": PASS if itemized else None, **dict.fromkeys(UNCONDITIONAL_GAPS)}
    provenance = _labels(itemized)
    gaps = check_provenance(claims, provenance)
    return {"schema": CLOSURE_SCHEMA, "run_id": run_id, "fit": fit, "status": CLOSURE_STATUS,
            "acceptance": ACCEPTANCE, "j0_sha256": j0_sha256, "j6_sha256": j6_sha256, "j8_sha256": j8_sha256,
            "streams": streams, "read": read.ref(), "claims": claims, "provenance": provenance, "gaps": gaps,
            "limits": {"fit_usd_cap": _plain(FIT_USD_CAP), "usd_ceiling": _plain(USD_CEILING),
                       "seconds_ceiling_assumed": SECONDS_CEILING},
            "residual_risks": list(RESIDUAL_RISKS), "terms": dict(terms_basis), "ledger_reconciled": False,
            "utc": utc}


def post_closure_record(*, run_id: str, fit: str, n: int, j12l_sha256: str, previous_sha256: str, read: PiRead,
                        envelope: Envelope, rounding_usd: Decimal, liability_after_usd: Decimal | None) -> dict:
    """PCC n for read n + 1, appended after J12L and never rewriting it: the read as displayed, its three-valued check,
    the liability after it (``null`` when a read without a unit leaves it unbounded) and any confirmed breach. A breach
    or an indeterminate check blocks every later advancement."""
    status, code = money_check(read, envelope, rounding_usd)
    return {"schema": POST_CLOSURE_SCHEMA, "run_id": run_id, "fit": fit, "n": n, "j12l_sha256": j12l_sha256,
            "previous_sha256": previous_sha256, "read": read.ref(), "displayed_total_usd": _plain(read.total),
            "display_unit_usd": _plain(read.unit), "check": status, "contradiction": code,
            "liability_after_usd": _plain(liability_after_usd),
            "provenance": {"displayed_total_usd": PI_SUPPLIED, "display_unit_usd": PI_SUPPLIED,
                           "check": DERIVED_FROM_BOUND_INPUTS, "liability_after_usd": DERIVED_FROM_BOUND_INPUTS}}


IDENTITY_FIELDS = ("run_id", "allocation_id", "m5_sha256")


def prior_binding(summary: Mapping[str, Any]) -> dict:
    """The first fit's state the second fit is admitted on (R6-S3, R6-S4): its identity, admitting J0 and record, its
    J12L, the exact accepted reads and the liability they carry."""
    return {"fit": summary["fit"], "app_id": summary["app_id"], "j0_sha256": summary["j0_sha256"],
            "admission_sha256": summary["admission_sha256"], "j12l_sha256": summary["j12l_sha256"],
            "reads": [read["sha256"] for read in summary["reads"]], "liability_usd": summary["liability_usd"]}


def _fit_entry(summary: Mapping[str, Any], fit: str, identity: tuple[str, str, str]) -> dict:
    refuse_unless(isinstance(summary, Mapping) and summary.get("fit") == fit
                  and tuple(summary.get(key) for key in IDENTITY_FIELDS) == identity
                  and _hex64(summary.get("j0_sha256")) and _hex64(summary.get("admission_sha256")),
                  "completion_unbound", "a fit's limited state is missing, another fit's or another run's or allocation's")
    refuse_unless(summary["capture_fault"] is None, "capture_tail_held",
                  "a fit's capture log has a damaged or incomplete tail: advancement holds")
    refuse_unless(summary["contradiction"] is None, "completion_contradicted",
                  "a read confirms a monetary breach: advancement holds")
    refuse_unless(not summary["indeterminate"] and summary["liability_usd"] is not None, "cost_indeterminate",
                  "a read cannot show it is within every bound, or leaves the liability unbounded: held")
    refuse_unless(summary["closed"] is True and summary["post_closure_valid"] is True and summary["pending"] == 0,
                  "completion_pending", "a fit is not closed or a later read is not yet recorded")
    credit = [read for read in summary["reads"] if read["purpose"] == PRE_FIT2_CREDIT]
    refuse_unless(len(credit) == (1 if fit == FITS[0] else 0), "completion_pending",
                  "the first fit needs its fresh read before the second fit's L1; the second fit needs none")
    return {"fit": fit, "j0_sha256": summary["j0_sha256"], "admission_sha256": summary["admission_sha256"],
            "j12l_sha256": summary["j12l_sha256"], "reads": [read["sha256"] for read in summary["reads"]],
            "post_closure": list(summary["post_closure"]), "liability_usd": summary["liability_usd"]}


def _transition(first: Mapping[str, Any], second: Mapping[str, Any]) -> bool:
    """The second fit was admitted on exactly this first fit: the same identity, J0, admission record and J12L, and
    the reads it was admitted on are a prefix of the first fit's current reads (later reads are kept, never dropped)."""
    prior, now = second.get("prior"), prior_binding(first)
    return (first.get("prior") is None and isinstance(prior, Mapping) and set(prior) == set(now)
            and all(prior[key] == now[key] for key in now if key not in ("reads", "liability_usd"))
            and type(prior["reads"]) is list and 0 < len(prior["reads"]) <= len(now["reads"])
            and now["reads"][:len(prior["reads"])] == prior["reads"])


def completion_record(*, run_id: str, allocation_id: str, m5_sha256: str,
                      summaries: Sequence[Mapping[str, Any]]) -> dict:
    """RUNL: both fits of this run and allocation, the second admitted on the first (R6-S4), closed in order, every read
    recorded and PASSing, and the run's liabilities within US$5. It satisfies the M-25/M-26 rehearsal prerequisite only
    and approves no study wave. It checks the summaries it is given: a future RUNL writer or advancement consumer must
    derive them freshly from the fits' current authorities, never from a cached one."""
    refuse_unless(len(summaries) == len(FITS), "completion_unbound", "the run has exactly two fits")
    identity = (run_id, allocation_id, m5_sha256)
    fits = [_fit_entry(summary, fit, identity) for summary, fit in zip(summaries, FITS)]
    refuse_unless(_transition(*summaries), "completion_unbound",
                  "the second fit was not admitted on this first fit's closure and reads")
    total = _exact(lambda: sum((Decimal(entry["liability_usd"]) for entry in fits), Decimal(0)))
    refuse_unless(total <= USD_CEILING, "usd_ceiling", "the run's carried liabilities exceed US$5.00")
    return {"schema": COMPLETION_SCHEMA, "run_id": run_id, "allocation_id": allocation_id, "m5_sha256": m5_sha256,
            "fits": fits, "run_liability_usd": _plain(total), "status": CLOSURE_STATUS, "satisfies": SATISFIES,
            "not_resolved": list(NOT_RESOLVED), "study_wave_go_ahead": False, "residual_risks": list(RESIDUAL_RISKS)}


def check_completion(raw: Any, *, run_id: str, allocation_id: str, m5_sha256: str,
                     summaries: Sequence[Mapping[str, Any]]) -> Decimal:
    """A historical RUNL against the fits' current state. The RUNL is never rewritten: each fit's recorded reads and
    post-closure records must be a prefix of the current ones, and any later breach, indeterminate or pending read, or
    liability above US$5, now holds advancement while the RUNL stays as it was. The run, allocation, M-5 pin and each
    fit's admitting identity must be the record's. Returns the current run liability."""
    doc = parse_strict(raw, limit=RECORD_MAX, canonical=True)
    refuse_unless(type(doc) is dict and doc.get("schema") == COMPLETION_SCHEMA and doc.get("run_id") == run_id
                  and doc.get("allocation_id") == allocation_id and doc.get("m5_sha256") == m5_sha256
                  and type(doc.get("fits")) is list and len(doc["fits"]) == len(FITS), "completion_unbound",
                  "not this run's limited completion")
    current = completion_record(run_id=run_id, allocation_id=allocation_id, m5_sha256=m5_sha256, summaries=summaries)
    entries = []
    for old, new, summary in zip(doc["fits"], current["fits"], summaries):
        refuse_unless(type(old) is dict and type(old.get("reads")) is list and type(old.get("post_closure")) is list,
                      "completion_unbound", "a fit entry is not exact")
        reads = summary["reads"][:len(old["reads"])]
        credit = sum(read["purpose"] == PRE_FIT2_CREDIT for read in reads)
        refuse_unless(reads and len(old["post_closure"]) == len(reads) - 1
                      and credit == (1 if new["fit"] == FITS[0] else 0), "completion_unbound",
                      "the completion record does not hold a complete closed read schedule")
        then = max([Decimal(summary["reservation_usd"]), *(Decimal(read["upper_usd"]) for read in reads)])
        entries.append({**new, "reads": [read["sha256"] for read in reads],
                        "post_closure": new["post_closure"][:len(old["post_closure"])], "liability_usd": _plain(then)})
    total = _exact(lambda: sum((Decimal(entry["liability_usd"]) for entry in entries), Decimal(0)))
    expected = {**current, "fits": entries, "run_liability_usd": _plain(total)}
    refuse_unless(canonical_bytes(expected, newline=True) == raw, "completion_unbound",
                  "the completion record is not a prefix of the fits' current records")
    return Decimal(current["run_liability_usd"])


__all__ = [
    "ACCEPTANCE",
    "ACCEPTANCE_AUTHORITY",
    "BREACH",
    "CAPTURE_COUNT_MAX",
    "CAPTURE_LINE_MAX",
    "CAPTURE_TOTAL_MAX",
    "CLOSING",
    "CLOSURE_SCHEMA",
    "CLOSURE_STATUS",
    "COMPLETION_SCHEMA",
    "INDETERMINATE",
    "LABELS",
    "OPERATOR_AUTHORITY",
    "OPERATOR_ROLE",
    "PASS",
    "PI_READ_SCHEMA",
    "POST_CLOSURE_SCHEMA",
    "PRE_FIT2_CREDIT",
    "REACHABILITY",
    "READS_MAX",
    "RESIDUAL_RISKS",
    "SUPPLEMENTAL",
    "UNCONDITIONAL_GAPS",
    "AccountingTail",
    "Allocation",
    "CaptureChain",
    "ChainedReceipt",
    "GuardPolicy",
    "PiRead",
    "PiWindow",
    "acceptance_authority",
    "allocation_check",
    "cash_attestation",
    "charge_quotient",
    "check_completion",
    "check_provenance",
    "closure_record",
    "completion_record",
    "display_unit",
    "domain_root",
    "effective_view",
    "guard",
    "guard_policy",
    "liability",
    "money_check",
    "observed_attempts",
    "operator_binding",
    "post_closure_record",
    "prior_binding",
    "read_capture_chain",
    "read_pi_reads",
    "receipt_line",
    "reservation",
    "reserved_view_check",
    "tail_record",
    "window_check",
]
