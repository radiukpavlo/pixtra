"""Two-fit rehearsal increment A.2a: generated desk interpreters behind the accepted limited_b boundaries (pure, CPU).

Scope: ``requests/20261027-1117_Codex_integrator_to_Stream2_A2A_GENERATED_DESK_SCOPE_Q1_Q4_FINAL_v2.md`` (SHA-256
``19a5b29c2eea89de25bd8fb5ec1268a0ab91d45ea9f6a767d319eb11ecc6a767``). The rehearsal stays NOT_LAUNCHED: no CLI route
reaches this module, and ``rehearse`` and ``reconcile`` still refuse ``cloud_route_disabled``.

* **What it is.** Pure interpreters of exact, bounded generated desk-record bytes, and :func:`desk_inputs`, which
  composes them into the accepted :class:`~cxr_audit.cloud.rehearsal_authority.CheckedInputs` fields ``window``,
  ``allocation``, ``accounting``, ``pi_reads``, ``read_pins`` and ``prior_state``. Every other field (``clock``,
  ``capture``, ``capture_log``, ``admission_pin``, ``go_ahead``, ``ledger_row``, ``accepted_source``, ``rate`` and the
  rest) stays ``None``. Each value returned is the accepted core type, unchanged in shape; constructing one is not an
  acceptance, and the core's own predicates (``window_check``, ``allocation_check``, ``cash_attestation``,
  ``tail_record``, ``read_pi_reads``, the guard and the prior checks) still decide everything. Every status this module
  reports is GENERATED_ONLY and NOT_OPERATIONAL; :func:`desk_status` says which roles are configured, not whether
  they are valid.
* **What it is not.** It opens, lists or follows no path, directory, link, glob or environment root, and it reads no
  real PI, account, billing, ledger or credit file. The desk storage, its root and links (A.3), the operational
  expected-pin and allowlist boundary (A.5), the capture collector and the clock (A.2b) are unavailable. With no
  configured source every field is ``None`` (``authority_unavailable``) and nothing is read, parsed or called.
* **Expected pins are consistency inputs only.** Each record arrives from an explicit generated supplier together with
  the SHA-256 the owned fixture expects; the bytes must equal that pin before they are interpreted. A pin, a matching
  schema or a supplier is not provenance, a signature, a complete inventory or an operational grant.
* **Current values, isolated roles.** Every lookup calls its role's supplier afresh and interprets an immutable bounded
  copy; nothing is cached across lookups, so a later read, contradiction or change is visible at the next one. Roles
  are lazy and independent: no all-desk gate stands in front of any boundary, so a missing or malformed financial or
  read record withholds no other role. The accepted stop-only route reads none of the allocation, accounting and read
  roles (``stop_context``'s contract), but it does read the window.
* **The window dependency of the stop (R-2, accepted by integrator ruling 1145 as a disclosed generated limitation).**
  ``stop_context`` reads the ``window`` boundary like the full context does, so the stop-only route still needs the
  window role and its current pin supplier. Every L1-bound window pin must stay in the supplier's current set for the
  fit's whole life, held and recovery stops included: append-only retention within WINDOW_PINS_MAX, never rotating an
  older live fit's pin out to admit a newer one. That is the supplier's obligation; this stateless parser has no pin
  history or store and proves no retention. A raising, malformed or over-cap supplier, or one that no longer lists the
  bound pin, withholds the safety stop: HELD ``boundary_failed``, with no intent, effect or round. The operational
  expected-pin boundary (A.5) inherits this obligation and must be qualified before any launch; nothing here qualifies
  it.
* **Completeness is asserted generated input.** ``complete`` and ``credits_only`` are copied exactly as typed booleans,
  never computed or promoted; no total, credit or attestation is filled in. That a generated record parses says nothing
  about real ledger completeness or about who made a PI statement.
* **The prior.** ``prior_state`` is the explicit fresh-authority boundary (R62-1): for this run's first fit only, each
  lookup rebuilds the full context with :func:`~cxr_audit.cloud.rehearsal_authority.fit_context` from the first fit's
  bytes fixed at L1 and the current inputs, then calls :func:`~cxr_audit.cloud.rehearsal_authority.authorize`. No
  authority is built by hand, cached, restored or deserialized, and a nested lookup refuses (``prior_recursive``).
* **Bounded.** One record is at most RECORD_MAX bytes and one PI read at most READ_RECORD_MAX, each checked before it is
  decoded or parsed; one fit's read set holds at most READS_MAX reads and a window pin set at most WINDOW_PINS_MAX
  pins, both checked on the tuple before any element is examined. The represented fits of an accounting view, at most
  the protocol's FITS (which the core requires the allocation to equal), are checked on the decoded, already
  byte-bounded record before they are copied. Refusals are fixed codes; no record, supplier or exception text is
  kept.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from cxr_audit.cloud.rehearsal_authority import (
    Authority,
    CheckedInputs,
    ProviderReaders,
    authorize,
    fit_context,
)
from cxr_audit.cloud.rehearsal_limited import (
    READ_RECORD_MAX,
    READS_MAX,
    AccountingTail,
    Allocation,
    PiWindow,
    pi_file_ref,
)
from cxr_audit.cloud.rehearsal_store import FitPaths
from cxr_audit.cloud.rehearsal_terms import (
    FITS,
    RECORD_MAX,
    RehearsalRefusal,
    check_run_fit,
    decimal_term,
    parse_strict,
    refuse_unless,
    sha256_hex,
    utc_seconds,
)

GENERATED_ONLY = "GENERATED_ONLY"
NOT_OPERATIONAL = "NOT_OPERATIONAL"
WINDOW_PINS_MAX = 8            # engineering bound on one window pin set; not a protocol, money or science value

# The generated desk carrier schemas (engineering names, 1117 Q2). Each carries an exact purpose that says what it is
# not; none is a PI decision, a reachable window, an M-5 approval, a cash-limit setting or a ledger observation.
WINDOW_SCHEMA = "cxr_audit.rehearsal_generated_desk_window/1"
ALLOCATION_SCHEMA = "cxr_audit.rehearsal_generated_desk_allocation/1"
ACCOUNTING_SCHEMA = "cxr_audit.rehearsal_generated_desk_accounting/1"
PURPOSES = {
    WINDOW_SCHEMA: "GENERATED_DESK_WINDOW_NOT_A_PI_CONFIRMATION",
    ALLOCATION_SCHEMA: "GENERATED_DESK_ALLOCATION_NOT_AN_M5_APPROVAL",
    ACCOUNTING_SCHEMA: "GENERATED_DESK_ACCOUNTING_NOT_A_LEDGER_OR_BILLING_READ",
}
WINDOW_FIELDS = frozenset({"schema", "purpose", "run_id", "fit", "start_utc", "end_utc", "confirmed_utc",
                           "reachability"})
ALLOCATION_FIELDS = frozenset({"schema", "purpose", "run_id", "allocation_id", "fits", "m5_sha256"})
ACCOUNTING_FIELDS = frozenset({"schema", "purpose", "run_id", "committed_usd", "in_flight_usd", "represented_usd",
                               "credits_remaining_usd", "credit_entry", "cash_limit_usd", "credits_only",
                               "attested_utc", "complete"})
# The CheckedInputs fields this module may set; every other field stays None.
DESK_FIELDS = ("window", "allocation", "accounting", "pi_reads", "read_pins", "prior_state")

_HEX64 = re.compile(r"[0-9a-f]{64}")
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")


# ---- what a generated caller supplies ----

@dataclass(frozen=True)
class DeskRecord:
    """One current generated desk record and the SHA-256 the owned fixture expects of it: a consistency input only,
    never provenance, a signature or an operational pin (A.5)."""
    raw: bytes
    sha256: str


@dataclass(frozen=True)
class ReadSet:
    """One fit's complete current accepted PI read set, in read-index order, and each read's expected pin."""
    raws: tuple[bytes, ...]
    pins: tuple[str, ...]


@dataclass(frozen=True)
class PriorSource:
    """The first fit's generated ingredients for a fresh authority: its journal layout, the bytes fixed at L1 (the
    durable admission record among them) and the current checked and provider boundaries. ``inputs`` is called on
    every lookup."""
    paths: FitPaths
    t0_utc: str
    weights_length: int
    cloud_raw: bytes
    terms_raw: bytes
    terms_sha256: str
    go_ahead_raw: bytes
    ledger_row_raw: bytes
    source_raw: bytes
    rate_raw: bytes
    admission_raw: bytes
    window_raw: bytes
    inputs: Callable[[], CheckedInputs]
    readers: ProviderReaders


@dataclass(frozen=True)
class DeskSources:
    """The generated role suppliers of one run, each ``None`` (the role unavailable) by default. ``window_pins``
    returns the current expected pins of the run's window records; ``allocation`` and ``accounting`` return the current
    :class:`DeskRecord`; ``reads(fit)`` returns the fit's current :class:`ReadSet`; ``prior`` names the first fit."""
    run_id: str
    window_pins: Callable[[], tuple] | None = None
    allocation: Callable[[], DeskRecord] | None = None
    accounting: Callable[[], DeskRecord] | None = None
    reads: Callable[[str], ReadSet] | None = None
    prior: PriorSource | None = None


# ---- plumbing ----

def _hex64(value: Any) -> bool:
    return type(value) is str and _HEX64.fullmatch(value) is not None


def _supplied(supplier: Callable, kind: type, *args: Any) -> Any:
    """One current value from a generated supplier: a raising supplier or another type grants nothing."""
    try:
        value = supplier(*args)
    except Exception:  # noqa: BLE001 - a supplier that raises grants nothing; its text is never kept
        raise RehearsalRefusal("desk_source_failed", "a generated desk source failed") from None
    refuse_unless(type(value) is kind, "desk_source_invalid", "a generated desk source returned another type")
    return value


def _pinned(record: DeskRecord) -> bytes:
    refuse_unless(type(record.raw) is bytes and 0 < len(record.raw) <= RECORD_MAX and _hex64(record.sha256),
                  "desk_record_invalid", "a desk record is not bounded, non-empty bytes with a SHA-256 pin")
    refuse_unless(sha256_hex(record.raw) == record.sha256, "desk_record_unpinned",
                  "a desk record is not the exact bytes its expected pin names")
    return record.raw


def _document(raw: bytes, schema: str, fields: frozenset[str]) -> dict:
    """The strict canonical record of one carrier schema and its exact purpose, interpreted only after its pin held."""
    try:
        doc = parse_strict(raw, limit=RECORD_MAX, canonical=True)
    except RehearsalRefusal:
        raise RehearsalRefusal("desk_record_invalid", "a desk record is not one canonical record") from None
    refuse_unless(type(doc) is dict and set(doc) == fields and doc["schema"] == schema
                  and doc["purpose"] == PURPOSES[schema], "desk_record_invalid",
                  "a desk record is not exactly its carrier schema and purpose")
    return doc


def _strings(doc: dict, *names: str) -> None:
    refuse_unless(all(type(doc[name]) is str for name in names), "desk_record_invalid",
                  "a desk record field is not a string")


def _decimals(doc: dict, *names: str) -> None:
    try:
        for name in names:
            decimal_term(doc[name], name)
    except RehearsalRefusal:
        raise RehearsalRefusal("desk_record_invalid", "a desk amount is not a nonnegative decimal string") from None


def _time(value: Any) -> None:
    try:
        utc_seconds(value, "desk time")
    except RehearsalRefusal:
        raise RehearsalRefusal("desk_record_invalid", "a desk time is not a strict UTC instant") from None


def _bound_run(doc: dict, run_id: str) -> None:
    refuse_unless(doc["run_id"] == run_id, "desk_record_unbound", "a desk record names another run")


# ---- the role interpreters ----

def read_window(raw: Any, *, run_id: str, pins: Callable[[], tuple]) -> PiWindow:
    """The ``window`` boundary: the exact window evidence bytes, equal to one of the run's current expected pins, as
    the accepted :class:`PiWindow`. Whether it covers L1, t0 and H is ``window_check``'s."""
    refuse_unless(type(raw) is bytes and 0 < len(raw) <= RECORD_MAX, "desk_record_invalid",
                  "the window is not bounded, non-empty bytes")
    current = _supplied(pins, tuple)
    refuse_unless(len(current) <= WINDOW_PINS_MAX and all(_hex64(pin) for pin in current), "desk_source_invalid",
                  "the window pins are not a bounded set of SHA-256 digests")
    refuse_unless(sha256_hex(raw) in current, "desk_record_unpinned", "the window is not a record its pins name")
    doc = _document(raw, WINDOW_SCHEMA, WINDOW_FIELDS)
    _strings(doc, "run_id", "fit", "start_utc", "end_utc", "confirmed_utc", "reachability")
    _bound_run(doc, run_id)
    refuse_unless(doc["fit"] in FITS, "desk_record_unbound", "the window names no fit of the allocation")
    return PiWindow(doc["run_id"], doc["fit"], doc["start_utc"], doc["end_utc"], doc["confirmed_utc"],
                    doc["reachability"])


def read_allocation(*, run_id: str, supplier: Callable[[], DeskRecord]) -> Allocation:
    """The ``allocation`` boundary: the run-wide allocation record, as the accepted :class:`Allocation`. Its order,
    fits, cap and M-5 binding are ``allocation_check``'s and the admission's."""
    doc = _document(_pinned(_supplied(supplier, DeskRecord)), ALLOCATION_SCHEMA, ALLOCATION_FIELDS)
    _strings(doc, "run_id", "allocation_id")
    _bound_run(doc, run_id)
    fits = doc["fits"]
    refuse_unless(_ID.fullmatch(doc["allocation_id"]) is not None and _hex64(doc["m5_sha256"])
                  and type(fits) is list and 0 < len(fits) <= len(FITS) and all(type(fit) is str for fit in fits),
                  "desk_record_invalid", "the allocation is not an identifier, ordered fit names and an M-5 digest")
    return Allocation(doc["allocation_id"], doc["run_id"], tuple(fits), doc["m5_sha256"])


def read_accounting(*, run_id: str, supplier: Callable[[], DeskRecord]) -> AccountingTail:
    """The ``accounting`` boundary: the run-wide accounting view and the PI credit entry it names, as the accepted
    :class:`AccountingTail`. Nothing is computed: ``complete`` and ``credits_only`` are copied as typed, and the
    attestation, the guard and the completeness check are the core's."""
    doc = _document(_pinned(_supplied(supplier, DeskRecord)), ACCOUNTING_SCHEMA, ACCOUNTING_FIELDS)
    _strings(doc, "run_id", "attested_utc")
    _bound_run(doc, run_id)
    _decimals(doc, "committed_usd", "in_flight_usd", "credits_remaining_usd", "cash_limit_usd")
    _time(doc["attested_utc"])
    represented = doc["represented_usd"]
    refuse_unless(type(represented) is dict and len(represented) <= len(FITS) and set(represented) <= set(FITS),
                  "desk_record_invalid", "the represented liabilities name fits outside the allocation")
    _decimals(represented, *represented)
    refuse_unless(pi_file_ref(doc["credit_entry"]), "desk_record_invalid",
                  "the accounting view does not name exactly one PI credit entry by path and SHA-256")
    refuse_unless(type(doc["credits_only"]) is bool and type(doc["complete"]) is bool, "desk_record_invalid",
                  "credits_only and complete are booleans, copied as typed")
    return AccountingTail(doc["committed_usd"], doc["in_flight_usd"], MappingProxyType(dict(represented)),
                          doc["credits_remaining_usd"], MappingProxyType(dict(doc["credit_entry"])),
                          doc["cash_limit_usd"], doc["credits_only"], doc["attested_utc"], doc["complete"])


def read_set(run_id: Any, fit: Any, *, desk_run: str, supplier: Callable[[str], ReadSet]) -> ReadSet:
    """One fit's complete current read set from one call of its supplier: bounded, each read its pin's exact bytes, in
    the order supplied. Interpretation, order, purposes and intervals are ``read_pi_reads``'s."""
    refuse_unless(run_id == desk_run and fit in FITS, "desk_record_unbound", "the read set of another run or fit")
    current = _supplied(supplier, ReadSet, fit)
    raws, pins = current.raws, current.pins
    refuse_unless(type(raws) is tuple and type(pins) is tuple and len(raws) == len(pins) <= READS_MAX,
                  "desk_source_invalid", "the read set is not two equal tuples within READS_MAX")
    refuse_unless(all(type(raw) is bytes and 0 < len(raw) <= READ_RECORD_MAX for raw in raws)
                  and all(_hex64(pin) for pin in pins), "desk_record_invalid",
                  "a read is not bounded, non-empty bytes with a SHA-256 pin")
    refuse_unless(all(sha256_hex(raw) == pin for raw, pin in zip(raws, pins)), "desk_record_unpinned",
                  "a read is not the exact bytes its expected pin names")
    return ReadSet(raws, pins)


def desk_pi_reads(run_id: Any, fit: Any, *, desk_run: str, supplier: Callable[[str], ReadSet]) -> tuple:
    """The ``pi_reads`` boundary: the raws of one call of the supplier. ``read_pins`` makes its own call, so a source
    that changes between them yields a pair the core refuses; nothing is retried, cached or renumbered."""
    return read_set(run_id, fit, desk_run=desk_run, supplier=supplier).raws


def desk_read_pins(run_id: Any, fit: Any, *, desk_run: str, supplier: Callable[[str], ReadSet]) -> tuple:
    """The ``read_pins`` boundary: the pins of one call of the supplier."""
    return read_set(run_id, fit, desk_run=desk_run, supplier=supplier).pins


def prior_authority(run_id: Any, fit: Any, *, desk_run: str, source: PriorSource) -> Authority:
    """The ``prior_state`` lookup: this run's first fit only, its full context rebuilt now by ``fit_context`` from the
    bytes fixed at L1 and the current inputs, then ``authorize`` on its journal. Nothing is cached or built by hand."""
    refuse_unless(run_id == desk_run and fit == FITS[0], "prior_request_invalid",
                  "a prior is this run's first fit only")
    inputs = _supplied(source.inputs, CheckedInputs)
    context = fit_context(run_id=desk_run, fit=FITS[0], t0_utc=source.t0_utc, weights_length=source.weights_length,
                          cloud_raw=source.cloud_raw, terms_raw=source.terms_raw, terms_sha256=source.terms_sha256,
                          go_ahead_raw=source.go_ahead_raw, ledger_row_raw=source.ledger_row_raw,
                          source_raw=source.source_raw, rate_raw=source.rate_raw, inputs=inputs,
                          admission_raw=source.admission_raw, window_raw=source.window_raw)
    return authorize(source.paths, context=context, inputs=inputs, readers=source.readers)


# ---- composition ----

def _prior_boundary(desk_run: str, source: PriorSource) -> Callable[[str, str], Authority]:
    active: list[bool] = []

    def prior_state(run_id: str, fit: str) -> Authority:
        refuse_unless(not active, "prior_recursive", "a prior lookup never runs inside another")
        active.append(True)
        try:
            return prior_authority(run_id, fit, desk_run=desk_run, source=source)
        finally:
            active.clear()
    return prior_state


def desk_inputs(sources: DeskSources | None) -> CheckedInputs:
    """The accepted boundaries the configured generated roles supply, and ``None`` for every other field. Nothing is
    read, parsed or called here; each boundary reads its own source when the core calls it."""
    if sources is None:
        return CheckedInputs()
    refuse_unless(type(sources) is DeskSources, "desk_invalid", "the desk sources are not the typed sources")
    check_run_fit(sources.run_id, FITS[0])
    run = sources.run_id
    suppliers = (sources.window_pins, sources.allocation, sources.accounting, sources.reads)
    prior_ok = sources.prior is None or (type(sources.prior) is PriorSource and callable(sources.prior.inputs))
    refuse_unless(all(supplier is None or callable(supplier) for supplier in suppliers) and prior_ok,
                  "desk_invalid", "a configured desk source is not callable")
    window, allocation, accounting, reads, prior = (*suppliers, sources.prior)

    def window_boundary(raw: bytes) -> PiWindow:
        return read_window(raw, run_id=run, pins=window)

    def allocation_boundary() -> Allocation:
        return read_allocation(run_id=run, supplier=allocation)

    def accounting_boundary() -> AccountingTail:
        return read_accounting(run_id=run, supplier=accounting)

    def reads_boundary(run_id: str, fit: str) -> tuple:
        return desk_pi_reads(run_id, fit, desk_run=run, supplier=reads)

    def pins_boundary(run_id: str, fit: str) -> tuple:
        return desk_read_pins(run_id, fit, desk_run=run, supplier=reads)

    return CheckedInputs(window=None if window is None else window_boundary,
                         allocation=None if allocation is None else allocation_boundary,
                         accounting=None if accounting is None else accounting_boundary,
                         pi_reads=None if reads is None else reads_boundary,
                         read_pins=None if reads is None else pins_boundary,
                         prior_state=None if prior is None else _prior_boundary(run, prior))


def desk_status(sources: DeskSources | None) -> dict:
    """Which roles are configured, without reading, parsing or calling any of them; never an operational status."""
    configured = {} if type(sources) is not DeskSources else {
        "window": sources.window_pins is not None, "allocation": sources.allocation is not None,
        "accounting": sources.accounting is not None, "pi_reads": sources.reads is not None,
        "read_pins": sources.reads is not None, "prior_state": sources.prior is not None}
    return {"mode": GENERATED_ONLY, "operational": NOT_OPERATIONAL,
            "roles": {name: "generated" if configured.get(name) else "unavailable" for name in DESK_FIELDS}}


__all__ = [
    "ACCOUNTING_SCHEMA",
    "ALLOCATION_SCHEMA",
    "DESK_FIELDS",
    "GENERATED_ONLY",
    "NOT_OPERATIONAL",
    "PURPOSES",
    "WINDOW_PINS_MAX",
    "WINDOW_SCHEMA",
    "DeskRecord",
    "DeskSources",
    "PriorSource",
    "ReadSet",
    "desk_inputs",
    "desk_pi_reads",
    "desk_read_pins",
    "desk_status",
    "prior_authority",
    "read_accounting",
    "read_allocation",
    "read_set",
    "read_window",
]
