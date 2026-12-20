"""Two-fit rehearsal attempt inventory: identity, lifecycle, marker and cost reconciliation (pure, CPU-only).

Contract: REV3 sections 4.3 to 4.7 and REV4 section 4.2. Only a provider record that Modal states in writing to be
complete for an App counts (Q-M9); until that record and its format are stated, element 3 stays BLOCKED and this
module reads only the normalized form below, which the provider record must be shown to map onto exactly. Nothing
here contacts a provider.

* **Each read on its own first** (REV4 section 4.2): a strict parse with no duplicate keys or floats, the complete
  membership as a set of task IDs with no duplicate, then the identity rules (I-1) and the lifecycle rules (I-2) for
  every entry.
* **The charged interval** (R2 and C-2 of the 1653 and 1714 rulings): the normalized start and end are the charged
  endpoints, so every entry of every read must lie inside [t0, t0 + H] and last no longer than P + S + T + L. A
  violation is a terminal ``provider_terms_contradicted``; times are never rounded or clamped to pass. The five-second
  tolerance applies to the created time only.
* **The billing relation** between billed seconds and that interval is whatever the Q-M9 mapping states, supplied as
  ``Expected.billing``; no relation is assumed here. Without a mapping the read is ``accounting_unmapped``, and an
  entry the mapping does not accept is ``accounting_failed``. Neither can become accounted or closed.
* **Then the two reads are compared,** first as membership sets, then entry by entry over every field, and only then
  in canonical order. Any difference is ``accounting_failed``.
* **Markers (I-3)** support the census and never replace it: each must match exactly one entry, nonces are unique,
  an entry without a marker is ``pre_marker`` with inventory times only, and no marker or zero-duration attempt is
  ever invented. The delivering marker embedded in the result must belong to a marked entry.
* **Cost (I-4):** the PI-entered compute charge against the inventory's billed seconds times r, within the rounding
  the terms record states.

``accounting_failed`` and ``envelope_breach`` are terminal: no closure (J12), no second fit, no replacement.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, localcontext
from typing import Any

from cxr_audit.cloud.rehearsal_frame import check_marker, parse_marker_line
from cxr_audit.cloud.rehearsal_terms import (
    PROVIDER_CLOCK_TOLERANCE_S,
    RECORD_MAX,
    REHEARSAL_PURPOSE,
    Lifecycle,
    RehearsalRefusal,
    Terms,
    after_fit_check,
    canonical_bytes,
    check_run_fit,
    decimal_term,
    parse_strict,
    refuse_unless,
    require_terms,
    sha256_hex,
    utc_seconds,
)

FUNCTION = "rehearse_fit"
READ_FIELDS = frozenset({"app_id", "entries"})
ENTRY_FIELDS = frozenset({"task_id", "app_id", "function", "function_call_id", "input_id", "created_utc",
                          "start_utc", "end_utc", "termination_cause", "billed_seconds"})
INVENTORY_SCHEMA = "cxr_audit.rehearsal_inventory/1"
COST_SCHEMA = "cxr_audit.rehearsal_cost/2"        # /2 binds the terms basis (REV5 R-b)
READS_REQUIRED = 2
BASIS_FIELDS = frozenset({"terms_sha256", "terms_schema", "terms_basis", "terms_purpose", "provider_terms",
                          "assumption_authority_sha256"})
_PROVIDER_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}")


def _failed(ok: Any, message: str) -> None:
    refuse_unless(ok, "accounting_failed", message)


def _contradicted(ok: Any, message: str) -> None:
    refuse_unless(ok, "provider_terms_contradicted", message)


_MAPPING_NAME = re.compile(r"[a-z][a-z0-9_]{0,63}")
_HEX64 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class BillingMapping:
    """The Q-M9 mapping between billed seconds and the charged interval: a named, versioned check bound to the SHA-256
    of the evidence that states it. ``accepts(entry, start, end, billed)`` gets a copy of the normalized entry and must
    return exactly ``True`` for billed seconds the mapping gives for that interval. Nothing in this module supplies one,
    and none is assumed: until Q-M9 states the mapping, accounting is ``accounting_unmapped``."""
    name: str
    version: int
    evidence_sha256: str
    accepts: Callable[[Mapping[str, Any], int, int, Decimal], bool]


def _mapping_ok(billing: Any) -> bool:
    return (type(billing) is BillingMapping and type(billing.name) is str
            and _MAPPING_NAME.fullmatch(billing.name) is not None and type(billing.version) is int
            and billing.version >= 1 and type(billing.evidence_sha256) is str
            and _HEX64.fullmatch(billing.evidence_sha256) is not None and callable(billing.accepts))


def _plain(value: Decimal) -> str:
    """A Decimal as a plain decimal string, never in exponent form (``str`` gives ``1E-7``)."""
    return format(value, "f")


def _id(value: Any) -> bool:
    """A provider ID such as ``ap-...``, ``ta-...`` or ``fc-...``: the frame marker's ID grammar."""
    return type(value) is str and _PROVIDER_ID.fullmatch(value) is not None


@dataclass(frozen=True)
class Expected:
    """What every entry is checked against: the journaled (J2) or uniquely recovered App ID, the submitted call's ID
    if it was journaled, t0, the fit's lifecycle bounds, the provider's stated termination causes and the stated
    billing mapping (``None`` until Q-M9 states one)."""
    run_id: str
    fit: str
    app_id: str
    function_call_id: str | None
    t0_utc: str
    lifecycle: Lifecycle
    termination_causes: tuple[str, ...]
    billing: BillingMapping | None = None


def expected_for(*, run_id: str, fit: str, app_id: str, function_call_id: str | None, t0_utc: str,
                 lifecycle: Lifecycle, terms: Terms, billing: BillingMapping | None = None) -> Expected:
    check_run_fit(run_id, fit)
    require_terms(terms, REHEARSAL_PURPOSE)                          # never a copied or hand-built Terms
    _failed(_id(app_id) and (function_call_id is None or _id(function_call_id)), "the expected App or call ID")
    utc_seconds(t0_utc, "t0")
    refuse_unless(billing is None or _mapping_ok(billing), "accounting_unmapped",
                  "the billing mapping is not a named, versioned, evidence-bound mapping")
    return Expected(run_id, fit, app_id, function_call_id, t0_utc, lifecycle, terms.termination_causes, billing)


def _entry(entry: Any, expected: Expected) -> dict:
    """I-1, I-2 and the charged interval for one entry; a missing or extra field is ``accounting_failed``."""
    _failed(type(entry) is dict and set(entry) == ENTRY_FIELDS, "an inventory entry lacks or adds a field")
    _failed(_id(entry["task_id"]), "a task ID is malformed")
    _failed(entry["app_id"] == expected.app_id, "an entry belongs to another App")
    _failed(entry["function"] == FUNCTION, "an entry belongs to another function")
    call = entry["function_call_id"]
    _failed(call is None or _id(call), "a function-call ID is malformed")
    _failed(expected.function_call_id is None or call == expected.function_call_id,
            "an entry belongs to another function call than the journaled one")
    _failed(entry["input_id"] is None or _id(entry["input_id"]), "an input ID is malformed")
    try:
        created = utc_seconds(entry["created_utc"], "created_utc")
        start = utc_seconds(entry["start_utc"], "start_utc")
        billed = decimal_term(entry["billed_seconds"], "billed_seconds")
    except RehearsalRefusal:
        raise RehearsalRefusal("accounting_failed", "an entry's times or billed seconds are malformed") from None
    t0 = utc_seconds(expected.t0_utc, "t0")
    _failed(created >= t0 - PROVIDER_CLOCK_TOLERANCE_S, "an entry was created before t0 - 5 s")
    _failed(entry["end_utc"] is not None and entry["termination_cause"] is not None,
            "an entry has not ended: no end time or no termination cause")
    try:
        end = utc_seconds(entry["end_utc"], "end_utc")
    except RehearsalRefusal:
        raise RehearsalRefusal("accounting_failed", "an entry's end time is malformed") from None
    _failed(entry["termination_cause"] in expected.termination_causes,
            "a termination cause is not in the provider's stated list")
    _failed(created <= start <= end, "an entry's created, start and end times are out of order")
    bounds = expected.lifecycle
    _contradicted(start >= t0, "an attempt's charged interval starts before t0")
    _contradicted(end <= t0 + bounds.horizon_s, "an attempt's charged interval ends after t0 + H")
    _contradicted(end - start <= bounds.per_attempt_s, "an attempt's charged interval is longer than P + S + T + L")
    return {**entry, "_billed": billed, "_interval": (start, end)}


@dataclass(frozen=True)
class InventoryRead:
    raw_sha256: str
    entries: Mapping[str, dict]           # task ID -> the exact entry
    billed_seconds: Mapping[str, Decimal]

    @property
    def canonical(self) -> bytes:
        return canonical_bytes([self.entries[task] for task in sorted(self.entries)], newline=False)


def read_inventory(raw: bytes, expected: Expected) -> InventoryRead:
    """One raw read, validated on its own: strict parse, complete membership, I-1, I-2 and the charged interval, the
    count and seconds bounds, then the billing mapping. A count or seconds failure is ``envelope_breach``, an interval
    outside the terms ``provider_terms_contradicted``, a missing mapping ``accounting_unmapped``; everything else that
    fails is ``accounting_failed``."""
    try:
        doc = parse_strict(raw, limit=RECORD_MAX, canonical=False)
    except RehearsalRefusal:
        raise RehearsalRefusal("accounting_failed", "an inventory read is not strict, bounded JSON") from None
    _failed(type(doc) is dict and set(doc) == READ_FIELDS and doc["app_id"] == expected.app_id
            and type(doc["entries"]) is list, "an inventory read is not this App's exact record")
    checked = [_entry(entry, expected) for entry in doc["entries"]]
    tasks = [entry["task_id"] for entry in checked]
    _failed(len(set(tasks)) == len(tasks), "a task ID repeats within one read")
    calls = {entry["function_call_id"] for entry in checked} - {None}
    _failed(len(calls) <= 1, "an inventory read holds more than one function-call ID")
    billed = {entry["task_id"]: entry.pop("_billed") for entry in checked}
    intervals = {entry["task_id"]: entry.pop("_interval") for entry in checked}
    bounds = expected.lifecycle
    refuse_unless(len(checked) <= bounds.n_total, "envelope_breach", "more attempts than N")
    refuse_unless(all(seconds <= bounds.per_attempt_s for seconds in billed.values()), "envelope_breach",
                  "an attempt billed more than P + S + T + L seconds")
    with localcontext() as context:
        context.prec = 60
        total = sum(billed.values(), Decimal(0))
    refuse_unless(total <= bounds.x_f_s, "envelope_breach", "the attempts billed more than X_f seconds")
    refuse_unless(expected.billing is not None, "accounting_unmapped",
                  "no stated mapping relates billed seconds to the charged interval (Q-M9)")
    for entry in checked:
        task = entry["task_id"]
        try:
            accepted = expected.billing.accepts(dict(entry), *intervals[task], billed[task])
        except Exception:  # noqa: BLE001 - a mapping that raises accounts nothing; its text is never echoed
            accepted = None
        _failed(accepted is True, f"attempt {task}'s billed seconds are not what the stated mapping gives")
    return InventoryRead(sha256_hex(raw), {entry["task_id"]: entry for entry in checked}, billed)


def compare_reads(first: InventoryRead, second: InventoryRead) -> None:
    """Membership sets, then every field of every entry, then the canonical order: any difference fails."""
    _failed(set(first.entries) == set(second.entries), "the two reads list different attempts")
    for task in sorted(first.entries):
        _failed(canonical_bytes(first.entries[task], newline=False)
                == canonical_bytes(second.entries[task], newline=False), f"attempt {task} differs between reads")
    _failed(first.canonical == second.canonical, "the two reads differ in canonical order")


def reconcile_markers(read: InventoryRead, marker_lines: Sequence[str], delivering: Mapping[str, Any] | None,
                      *, run_id: str, fit: str) -> dict[str, str]:
    """I-3. Returns each task ID's class, ``marked`` or ``pre_marker``. A marker that does not parse, names another
    run or fit, has no entry, repeats a nonce or disagrees with its entry's IDs fails; so does a delivering marker
    that is not one of the parsed markers of a marked entry."""
    markers = []
    for line in marker_lines:
        try:
            markers.append(parse_marker_line(line, run_id=run_id, fit=fit))
        except RehearsalRefusal:
            raise RehearsalRefusal("accounting_failed", "a marker line is malformed or names another run") from None
    nonces = [marker["nonce"] for marker in markers]
    _failed(len(set(nonces)) == len(nonces), "a marker nonce repeats")
    classes = dict.fromkeys(read.entries, "pre_marker")
    for marker in markers:
        entry = read.entries.get(marker["task_id"])
        _failed(entry is not None, "a marker has no inventory entry")
        for key in ("function_call_id", "input_id"):
            _failed(marker[key] is None or marker[key] == entry[key], f"a marker's {key} is not its entry's")
        classes[marker["task_id"]] = "marked"
    if delivering is not None:
        try:
            check_marker(delivering, run_id=run_id, fit=fit)
        except RehearsalRefusal:
            raise RehearsalRefusal("accounting_failed", "the delivering marker is malformed") from None
        wanted = canonical_bytes(delivering, newline=False)
        _failed(any(canonical_bytes(marker, newline=False) == wanted for marker in markers),
                "the delivering marker is not one of the streamed markers")
    return classes


def inventory_record(reads: Sequence[bytes], expected: Expected, marker_lines: Sequence[str],
                     delivering: Mapping[str, Any] | None) -> dict:
    """J9's content: at least two reads, each validated, compared, then the markers. Raises the terminal reason."""
    refuse_unless(len(reads) >= READS_REQUIRED, "accounting_failed", "the inventory needs two reads at least")
    parsed = [read_inventory(raw, expected) for raw in reads]
    for later in parsed[1:]:
        compare_reads(parsed[0], later)
    classes = reconcile_markers(parsed[0], marker_lines, delivering, run_id=expected.run_id, fit=expected.fit)
    with localcontext() as context:
        context.prec = 60
        total = sum(parsed[0].billed_seconds.values(), Decimal(0))
    return {"schema": INVENTORY_SCHEMA, "run_id": expected.run_id, "fit": expected.fit, "app_id": expected.app_id,
            "reads_sha256": [read.raw_sha256 for read in parsed],
            "entries": [parsed[0].entries[task] for task in sorted(parsed[0].entries)],
            "classes": {task: classes[task] for task in sorted(classes)}, "attempts": len(classes),
            "billed_seconds": _plain(total),
            "delivering_task_id": None if delivering is None else delivering["task_id"]}


def reconcile_cost(record: Mapping[str, Any], billed_items_usd: Mapping[str, Any], *, terms_basis: Mapping[str, Any],
                   rate_usd_per_s: Decimal, rounding_usd: Decimal) -> dict:
    """I-4 and the after-fit check. The PI-entered ``compute`` charge must equal billed seconds times r within the
    stated rounding; every other charged item (egress, retention, other fees) is added to the actual total, which
    with the billed seconds must stay inside the ceilings, or the fit is a terminal ``envelope_breach``."""
    _failed(type(billed_items_usd) is dict and "compute" in billed_items_usd
            and all(type(name) is str and name.isidentifier() for name in billed_items_usd),
            "the PI-entered charges must name a compute item")
    try:
        items = {name: decimal_term(value, f"billed {name}") for name, value in billed_items_usd.items()}
        seconds = decimal_term(record["billed_seconds"], "billed_seconds")
    except RehearsalRefusal:
        raise RehearsalRefusal("accounting_failed", "a charge is not a nonnegative decimal string") from None
    refuse_unless(type(rate_usd_per_s) is Decimal and rate_usd_per_s.is_finite() and rate_usd_per_s > 0
                  and type(rounding_usd) is Decimal and rounding_usd.is_finite() and rounding_usd >= 0,
                  "money_invalid", "the rate and the rounding must be finite Decimals")
    refuse_unless(isinstance(terms_basis, Mapping) and set(terms_basis) == BASIS_FIELDS, "money_invalid",
                  "the cost core binds the exact terms basis record")
    with localcontext() as context:
        context.prec = 60
        expected_compute = seconds * rate_usd_per_s
        difference = abs(items["compute"] - expected_compute)
        actual_total = sum(items.values(), Decimal(0))
    _failed(difference <= rounding_usd, "the compute charge differs from billed seconds times r beyond rounding")
    after_fit_check(billed_seconds=seconds, actual_total_usd=actual_total)
    return {"schema": COST_SCHEMA, "run_id": record["run_id"], "fit": record["fit"], "terms": dict(terms_basis),
            "billed_items_usd": {name: _plain(value) for name, value in sorted(items.items())},
            "billed_seconds": _plain(seconds), "rate_usd_per_s": _plain(rate_usd_per_s),
            "expected_compute_usd": _plain(expected_compute), "difference_usd": _plain(difference),
            "rounding_usd": _plain(rounding_usd), "actual_total_usd": _plain(actual_total)}


def marker_lines_from(log_lines: Iterable[str], prefix: str) -> list[str]:
    """The streamed lines that claim to be markers; everything else in the log is ignored, never interpreted."""
    return [line for line in log_lines if type(line) is str and line.startswith(prefix)]


__all__ = [
    "COST_SCHEMA",
    "ENTRY_FIELDS",
    "FUNCTION",
    "INVENTORY_SCHEMA",
    "BillingMapping",
    "Expected",
    "InventoryRead",
    "compare_reads",
    "expected_for",
    "inventory_record",
    "marker_lines_from",
    "read_inventory",
    "reconcile_cost",
    "reconcile_markers",
]
