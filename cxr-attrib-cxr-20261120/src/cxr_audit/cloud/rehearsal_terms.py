"""Two-fit synthetic Modal rehearsal: strict records, the lifecycle envelope and the exact US$5 ceiling (pure, CPU).

Contract: REV3 (``requests/20261024-0007_stream2_two_fit_rehearsal_CONTRACT_REV3_R1_R5.md``) with the sections that
REV4 (``requests/20261024-0110_stream2_two_fit_rehearsal_CONTRACT_REV4_R2_R3_R6.md``) replaces, under the binding
rulings B1 to B4 of ``reviews/20261024_two_fit_rehearsal_REV4_integrator_disposition.md``, and REV5
(``requests/20261025-1918_stream2_to_Codex_integrator_rehearsal_CONTRACT_REV5_M4_M6_delta.md``) as accepted AS
MODIFIED by R-a and R-b of
``requests/20261025-1928_Codex_integrator_to_Stream2_REV5_Ra_Rb_ACCEPT_AS_MODIFIED_DESIGN_ONLY.md``.
The rehearsal stays NOT_LAUNCHED.

* **The ceiling (PI1857 M-6, R-a).** The run total is US$5.00. Each fit keeps the 300 aggregate billable seconds of
  reading A and its exact admitted envelope; US$2.50 is an additional equal-share cap per fit, before and after it,
  never a replacement for either.
* **Two terms schemas (R-b).** ``cxr_audit.modal_provider_terms/1`` is the legacy written-provider record, read exactly
  as before and never reinterpreted. ``cxr_audit.modal_provider_terms/2`` names its ``basis``: ``modal_written`` keeps
  the provider-source rules, and ``pi_m4_residual_risk_synthetic`` records the PI's M-4 acceptance of residual provider
  risk as explicit ASSUMED terms, with the PI FINAL file's path, SHA-256 and verbatim M-4 text as its only source. It
  is not a provider statement and carries no question or receipt time.
* **Purpose (R-b).** Every read names its purpose. The M-4 basis is accepted only for the fixed two-fit synthetic
  rehearsal; a study stage or wave refuses it with ``terms_basis_not_for_study_waves``, and an omitted or unknown
  purpose refuses. :func:`require_terms` repeats the check downstream, and only :func:`read_terms` marks a
  :class:`Terms` as checked, so a copy or a hand-built object authorizes nothing.
* **Honest limits.** Under the M-4 basis every bound is a planned bound UNDER ASSUMPTIONS. The reservation and the
  after-fit checks are accounting and decision controls: they do not make the provider enforce US$5.00, stop charges
  at once, bound starts nobody observed or reimburse an overrun. An observation that contradicts an assumption is
  terminal, and a term the evidence cannot show stays NOT_OBSERVABLE (:func:`assumption_report`).

This module reads no file, makes no provider call and imports no cloud client. Every term is a :class:`~decimal.Decimal`
taken from a decimal string, never from a float. Money rounds up (``ROUND_CEILING``) to 6 decimal places of a US
dollar, seconds and bytes round up to integers, counts are positive integers, and every comparison is exact: the
project guard's float tolerance never applies here.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import ROUND_CEILING, Decimal, localcontext
from types import MappingProxyType
from typing import Any

# ---- the constants fixed in code (REV3 section 3.1; REV4 sections 3.2, 6.2 and 7.3) ----
S_STARTUP = 30                          # startup_timeout per attempt, seconds
T_EXECUTION = 60                        # timeout per attempt, seconds
D_CLIENT = S_STARTUP + T_EXECUTION + 15  # the client deadline after t0: a control, never part of a proof
C_CLIENT = 300                          # three stop rounds of 30 s subprocess timeouts and 10 s waits: local, not proved
SECONDS_CEILING = 300                   # reading A: aggregate billable seconds per fit (kept by R-a)
USD_CEILING = Decimal("5.00")           # the PI's total for both fits (PI1857 M-6)
FIT_USD_CAP = Decimal("2.50")           # R-a: an additional equal-share cap per fit, before and after it
PER_FIT_BYTES = 256 * 2**20             # every transported byte of one fit
TOTAL_BYTES = 512 * 2**20               # every transported byte of both fits
INPUT_CAP = 4 * 2**10                   # I_cap: the synthetic input payload per attempt
OUTPUT_CAP = 64 * 2**10                 # G_cap: container output per attempt
FRAME_PREFIX = 16                       # MAGIC plus the 8-byte header length
HEADER_MAX = 64 * 2**10                 # len(Hd) bound, so a refusal frame is at most 16 + 64 KiB
PROVIDER_CLOCK_TOLERANCE_S = 5          # created times earlier than t0 - 5 s fail identity (a false refusal only)
GIB = Decimal(2**30)
USD_PLACES = Decimal("0.000001")
LEDGER_PLACES = Decimal("0.0001")       # the legacy ledger's ``:.4f`` precision
FITS = ("convnext_tiny", "resnet50")    # ConvNeXt-T first; the fit identity is the architecture name
REHEARSAL_GPU, REHEARSAL_CPU, REHEARSAL_MEMORY_GIB = "L40S", 4, 16
TERMS_SCHEMA = "cxr_audit.modal_provider_terms/1"     # legacy: written provider sources only, no basis field
TERMS_SCHEMA_V2 = "cxr_audit.modal_provider_terms/2"  # names its basis and purpose (R-b)
BASIS_WRITTEN = "modal_written"
BASIS_M4 = "pi_m4_residual_risk_synthetic"
BASES = (BASIS_WRITTEN, BASIS_M4)
REHEARSAL_PURPOSE = "two_fit_synthetic_rehearsal"     # the only purpose that accepts the M-4 basis
STUDY_PURPOSES = ("S06", "S07", "S08", "S09", "W1", "W2", "W2b", "W3", "W4")
PURPOSES = (REHEARSAL_PURPOSE, *STUDY_PURPOSES)
ASSUMED_UNDER_M4 = "ASSUMED_UNDER_M4"
BLOCKED_PROVIDER_TERMS = "BLOCKED_PROVIDER_TERMS"
# The M-4 authority, pinned exactly: the PI FINAL file of 25 October 2026 and the chosen answer's text.
PI_M4_AUTHORITY_PATH = "requests/20261025-1857_PI_Modal_acceleration_interview_FINAL.md"
PI_M4_AUTHORITY_SHA256 = "f2409804f97220f9e30603454284ddb8411ba8852a2ad241df46a6ad7b687992"
PI_M4_AUTHORITY_UTC = "2026-10-25T16:57:00Z"          # its header: 25 October 2026, 18:57 Kyiv (UTC+02:00)
PI_M4_VERBATIM = ("Accept residual provider risk for this synthetic rehearsal only: no study data, credits only, $0 "
                  "spend limit, app timeouts, every restart logged. The rehearsal measures restart/billing/retention "
                  "behaviour itself. Modal's reply, when it comes, feeds the study-wave decision.")
M4_NOTE = ("planned bounds UNDER ASSUMPTIONS (PI M-4 residual provider risk, synthetic rehearsal only); reservation "
           "and reconciliation are accounting and decision controls that do not make the provider enforce the "
           "ceiling, stop charges at once, bound unobserved starts or reimburse an overrun; a contradicted "
           "assumption is terminal and an unobservable term stays NOT_OBSERVABLE")
WINDOW_KINDS = ("absolute", "sliding", "fixed")
RECORD_MAX = 2**20


class RehearsalRefusal(PermissionError):
    """A typed refusal: ``reason`` is a stable code; the message never echoes raw input."""

    def __init__(self, reason: str, message: str):
        super().__init__(f"{reason}: {message}")
        self.reason = reason


def refuse_unless(ok: Any, reason: str, message: str) -> None:
    if not ok:
        raise RehearsalRefusal(reason, message)


_RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")


def check_run_fit(run_id: Any, fit: Any) -> None:
    refuse_unless(type(run_id) is str and _RUN_ID.fullmatch(run_id) is not None, "run_invalid",
                  "the run ID must be a short identifier")
    refuse_unless(fit in FITS, "fit_invalid", "the fit must be convnext_tiny or resnet50")


# ---- strict, canonical JSON (no floats anywhere: decimals travel as strings) ----

def _check_value(value: Any, depth: int = 0) -> None:
    refuse_unless(depth <= 32, "record_invalid", "the record nests deeper than 32 levels")
    if value is None or type(value) in (bool, int, str):
        return
    if type(value) is list:
        for item in value:
            _check_value(item, depth + 1)
        return
    refuse_unless(type(value) is dict and all(type(key) is str for key in value), "record_invalid",
                  "a record holds only null, booleans, integers, strings, lists and string-keyed objects")
    for item in value.values():
        _check_value(item, depth + 1)


def canonical_bytes(obj: Any, *, newline: bool) -> bytes:
    """Sorted keys, compact separators, UTF-8 without escapes, no float; a journal record ends with one LF."""
    _check_value(obj)
    try:
        text = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        raw = text.encode("utf-8")
    except (ValueError, UnicodeEncodeError):
        raise RehearsalRefusal("record_invalid", "the record cannot be serialized canonically") from None
    return raw + b"\n" if newline else raw


def _no_duplicates(pairs):
    keys = [key for key, _ in pairs]
    refuse_unless(len(keys) == len(set(keys)), "record_invalid", "duplicate keys")
    return dict(pairs)


def _no_float(_text):
    raise RehearsalRefusal("record_invalid", "a float; decimals travel as strings")


def _no_constant(_text):
    raise RehearsalRefusal("record_invalid", "NaN or Infinity")


def parse_strict(raw: bytes, *, limit: int, canonical: bool, newline: bool = True) -> Any:
    """Bounded before decoding; duplicate keys, floats and NaN refuse; a canonical record must re-serialize to
    ``raw``."""
    refuse_unless(type(raw) is bytes and 0 < len(raw) <= limit, "record_invalid", "not bounded, non-empty bytes")
    try:
        obj = json.loads(raw.decode("utf-8"), object_pairs_hook=_no_duplicates, parse_float=_no_float,
                         parse_constant=_no_constant)
    except RehearsalRefusal:
        raise
    except (UnicodeDecodeError, ValueError, RecursionError):
        raise RehearsalRefusal("record_invalid", "not strict UTF-8 JSON") from None
    if canonical:
        refuse_unless(canonical_bytes(obj, newline=newline) == raw, "record_invalid", "not the canonical bytes")
    else:
        _check_value(obj)
    return obj


def sha256_hex(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


# ---- exact numbers ----

_DECIMAL = re.compile(r"(0|[1-9][0-9]{0,17})(\.[0-9]{1,12})?")
_HEX64 = re.compile(r"[0-9a-f]{64}")
_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def decimal_term(value: Any, name: str) -> Decimal:
    """A finite, nonnegative decimal string such as ``"0.00062992"``; floats, exponents and signs refuse."""
    refuse_unless(type(value) is str and _DECIMAL.fullmatch(value) is not None, "term_invalid",
                  f"{name} must be a nonnegative decimal string")
    return Decimal(value)


def count_term(value: Any, name: str, *, minimum: int = 1, maximum: int = 10**6) -> int:
    refuse_unless(type(value) is int and minimum <= value <= maximum, "term_invalid",
                  f"{name} must be an integer from {minimum} to {maximum}")
    return value


def ceil_int(value: Decimal) -> int:
    return int(value.to_integral_value(rounding=ROUND_CEILING))


def ceil_usd(value: Decimal) -> Decimal:
    return value.quantize(USD_PLACES, rounding=ROUND_CEILING)


def _exact(operation):
    """Evaluate ``operation`` with 60 digits and rounding toward +infinity, so a rounded result never under-reserves."""
    with localcontext() as context:
        context.prec = 60
        context.rounding = ROUND_CEILING
        return operation()


# ---- the provider terms record ----

TERM_FIELDS = frozenset({
    "n_w", "window_kind", "window_s", "p_s", "l_s", "sigma_s", "lambda_s", "h_max_s", "o_ser_bytes",
    "egress_usd_per_gib", "retention_usd", "other_fees_usd", "inventory_settle_s", "inventory_complete",
    "listing_settle_s", "listing_complete", "cost_rounding_usd", "timeouts_enforced_per_attempt",
    "termination_causes"})
SOURCE_FIELDS = frozenset({"question", "verbatim", "received_utc"})
M4_SOURCE = {"authority_path": PI_M4_AUTHORITY_PATH, "authority_sha256": PI_M4_AUTHORITY_SHA256,
             "verbatim": PI_M4_VERBATIM}
V1_FIELDS = frozenset({"schema", "recorded_utc", "sources", "terms"})
V2_WRITTEN_FIELDS = V1_FIELDS | {"basis", "purpose"}
V2_M4_FIELDS = V2_WRITTEN_FIELDS | {"labels", "limitations"}
LIMITATION_MAX = 512
_QUESTION = re.compile(r"Q-M[1-9][0-9]?")
_UTC_SECONDS = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z")
_CAUSE = re.compile(r"[a-z][a-z0-9_]{0,63}")


def utc_seconds(value: Any, name: str) -> int:
    """A strict ``YYYY-MM-DDTHH:MM:SSZ`` instant as integer seconds since the epoch."""
    refuse_unless(type(value) is str and _UTC_SECONDS.fullmatch(value) is not None, "term_invalid",
                  f"{name} must be a UTC instant YYYY-MM-DDTHH:MM:SSZ")
    try:
        moment = datetime.datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=datetime.UTC)
    except ValueError:
        raise RehearsalRefusal("term_invalid", f"{name} is not a calendar instant") from None
    return int(moment.timestamp())


_TERMS_CHECKED = object()


@dataclass(frozen=True)
class Terms:
    """The finite terms: from a written provider statement (REV4 section 3.2), or ASSUMED under the PI's M-4 for the
    synthetic rehearsal only (R-b). Build it only with :func:`read_terms`."""
    sha256: str
    schema: str
    basis: str
    purpose: str
    recorded_utc: str
    limitations: tuple[str, ...]
    n_w: int
    window_kind: str
    window_s: Decimal | None
    p_s: Decimal
    l_s: Decimal
    sigma_s: Decimal | None
    lambda_s: Decimal | None
    h_max_s: Decimal | None
    o_ser_bytes: int
    egress_usd_per_gib: Decimal
    retention_usd: Decimal
    other_fees_usd: Decimal
    inventory_settle_s: Decimal
    listing_settle_s: Decimal | None
    listing_complete: bool
    cost_rounding_usd: Decimal
    termination_causes: tuple[str, ...]
    # Set only by read_terms. Not an init field, so dataclasses.replace yields an unchecked copy.
    checked: object = field(default=None, init=False, repr=False, compare=False)

    @property
    def provider_terms(self) -> str:
        """The label every output carries: ASSUMED_UNDER_M4, or BLOCKED_PROVIDER_TERMS for a written-provider record,
        which no Modal reply has yet made an accepted provider statement."""
        return ASSUMED_UNDER_M4 if self.basis == BASIS_M4 else BLOCKED_PROVIDER_TERMS

    def basis_record(self) -> dict:
        """The schema, basis, purpose and source binding, for J0, envelopes, plans and reports."""
        return {"terms_sha256": self.sha256, "terms_schema": self.schema, "terms_basis": self.basis,
                "terms_purpose": self.purpose, "provider_terms": self.provider_terms,
                "assumption_authority_sha256": PI_M4_AUTHORITY_SHA256 if self.basis == BASIS_M4 else None}


def _optional_decimal(value: Any, name: str) -> Decimal | None:
    return None if value is None else decimal_term(value, name)


def check_purpose(purpose: Any, basis: str) -> str:
    """The purpose must be named and known; the M-4 basis is for the fixed two-fit synthetic rehearsal only."""
    refuse_unless(type(purpose) is str and purpose in PURPOSES, "purpose_invalid",
                  "the terms purpose must be the synthetic rehearsal or a named study stage or wave")
    refuse_unless(basis != BASIS_M4 or purpose not in STUDY_PURPOSES, "terms_basis_not_for_study_waves",
                  "the PI M-4 assumed terms are for the synthetic rehearsal only, never a study stage or wave")
    refuse_unless(basis != BASIS_M4 or purpose == REHEARSAL_PURPOSE, "purpose_invalid",
                  "the PI M-4 assumed terms need the synthetic rehearsal purpose")
    return purpose


def require_terms(terms: Any, purpose: Any) -> Terms:
    """The downstream check: a :class:`Terms` built by :func:`read_terms` for exactly this purpose, whose basis the
    purpose accepts. A copy, a hand-built object or another purpose's terms refuse."""
    refuse_unless(type(terms) is Terms and terms.checked is _TERMS_CHECKED, "terms_unchecked",
                  "the terms were not built by the strict reader")
    check_purpose(purpose, terms.basis)
    refuse_unless(terms.purpose == purpose, "terms_purpose_mismatch", "the terms were read for another purpose")
    return terms


def _sources(doc: dict, basis: str) -> None:
    sources = doc["sources"]
    if basis == BASIS_M4:
        # R-b: the PI FINAL file is the only source; no question, provider quote or receipt time is invented.
        refuse_unless(sources == [M4_SOURCE], "terms_invalid",
                      "the M-4 basis has exactly one source: the pinned PI FINAL path, SHA-256 and M-4 text")
        return
    refuse_unless(type(sources) is list and sources, "terms_invalid", "the record must quote its provider sources")
    for source in sources:
        refuse_unless(type(source) is dict and set(source) == SOURCE_FIELDS
                      and type(source["question"]) is str and _QUESTION.fullmatch(source["question"]) is not None
                      and type(source["verbatim"]) is str and source["verbatim"].strip() != "",
                      "terms_invalid", "every source is a question, its verbatim reply and its receipt time")
        utc_seconds(source["received_utc"], "received_utc")


def _limitations(doc: dict) -> tuple[str, ...]:
    refuse_unless(doc["labels"] == {name: "ASSUMED" for name in TERM_FIELDS}, "terms_invalid",
                  "every term of the M-4 basis is labelled ASSUMED")
    items = doc["limitations"]
    refuse_unless(type(items) is list and items
                  and all(type(item) is str and item.strip() == item != "" and len(item) <= LIMITATION_MAX
                          for item in items) and len(set(items)) == len(items), "terms_invalid",
                  "the M-4 basis states its known limitations as distinct, non-empty strings")
    return tuple(items)


def read_terms(raw: bytes, expected_sha256: str, *, purpose: Any = None) -> Terms:
    """The hash-pinned terms record, read for a named purpose. A missing, unbounded or best-effort term is ``null`` or
    absent, and refuses where a proof needs it; nothing defaults to zero or true."""
    refuse_unless(type(expected_sha256) is str and _HEX64.fullmatch(expected_sha256) is not None,
                  "terms_unpinned", "the terms record must be pinned by a lowercase SHA-256")
    refuse_unless(type(raw) is bytes and sha256_hex(raw) == expected_sha256, "terms_unpinned",
                  "the terms record does not have its pinned SHA-256")
    doc = parse_strict(raw, limit=RECORD_MAX, canonical=True)
    refuse_unless(type(doc) is dict and doc.get("schema") in (TERMS_SCHEMA, TERMS_SCHEMA_V2), "terms_invalid",
                  "not a provider terms record")
    if doc["schema"] == TERMS_SCHEMA:
        refuse_unless(set(doc) == V1_FIELDS, "terms_invalid", "not a provider terms record")
        basis = BASIS_WRITTEN                                        # /1 is the legacy written-provider record
    else:
        refuse_unless(doc.get("basis") in BASES, "terms_basis_invalid", "the /2 basis is not a known basis")
        basis = doc["basis"]
        refuse_unless(set(doc) == (V2_M4_FIELDS if basis == BASIS_M4 else V2_WRITTEN_FIELDS), "terms_invalid",
                      "not the exact field set of its basis")
    recorded = utc_seconds(doc["recorded_utc"], "recorded_utc")      # under M-4, the assumption's own recorded time
    refuse_unless(basis != BASIS_M4 or recorded >= utc_seconds(PI_M4_AUTHORITY_UTC, "authority"),
                  "assumption_time_invalid", "an M-4 assumption record cannot predate the PI FINAL it rests on")
    _sources(doc, basis)
    limitations = _limitations(doc) if basis == BASIS_M4 else ()
    t = doc["terms"]
    refuse_unless(type(t) is dict and set(t) == TERM_FIELDS, "terms_invalid", "the terms are not the exact field set")
    refuse_unless(t["window_kind"] in WINDOW_KINDS, "window_kind_unstated",
                  "the window kind of N_w must be absolute, sliding or fixed")
    # Under M-4 both are ASSUMED true, exactly the residual risk the PI accepted; never relabelled observed or proved.
    refuse_unless(t["inventory_complete"] is True, "inventory_unproved",
                  "no provider record is stated complete for a stopped App (Q-M9)")
    refuse_unless(t["timeouts_enforced_per_attempt"] is True, "timeouts_unproved",
                  "startup_timeout and timeout must be provider-enforced per attempt")
    refuse_unless(type(t["listing_complete"]) is bool, "terms_invalid", "listing_complete must be a boolean")
    causes = t["termination_causes"]
    refuse_unless(type(causes) is list and causes
                  and all(type(c) is str and _CAUSE.fullmatch(c) is not None for c in causes)
                  and len(set(causes)) == len(causes),
                  "terms_invalid", "the provider's termination causes must be a non-empty list of distinct codes")
    window = _optional_decimal(t["window_s"], "window_s")
    refuse_unless((t["window_kind"] == "absolute") == (window is None), "window_kind_unstated",
                  "an absolute N_w has no window; a windowed N_w needs its window length")
    refuse_unless(window is None or window > 0, "term_invalid", "the window length must be positive")
    if doc["schema"] == TERMS_SCHEMA_V2:
        check_purpose(doc["purpose"], basis)                         # the record's own purpose first
        refuse_unless(doc["purpose"] == check_purpose(purpose, basis), "terms_purpose_mismatch",
                      "the record was written for another purpose")
    check_purpose(purpose, basis)
    terms = Terms(sha256=expected_sha256, schema=doc["schema"], basis=basis, purpose=purpose,
                  recorded_utc=doc["recorded_utc"], limitations=limitations, n_w=count_term(t["n_w"], "n_w"), window_kind=t["window_kind"],
                  window_s=window, p_s=decimal_term(t["p_s"], "p_s"), l_s=decimal_term(t["l_s"], "l_s"),
                  sigma_s=_optional_decimal(t["sigma_s"], "sigma_s"),
                  lambda_s=_optional_decimal(t["lambda_s"], "lambda_s"),
                  h_max_s=_optional_decimal(t["h_max_s"], "h_max_s"),
                  o_ser_bytes=count_term(t["o_ser_bytes"], "o_ser_bytes", minimum=0, maximum=PER_FIT_BYTES),
                  egress_usd_per_gib=decimal_term(t["egress_usd_per_gib"], "egress_usd_per_gib"),
                  retention_usd=decimal_term(t["retention_usd"], "retention_usd"),
                  other_fees_usd=decimal_term(t["other_fees_usd"], "other_fees_usd"),
                  inventory_settle_s=decimal_term(t["inventory_settle_s"], "inventory_settle_s"),
                  listing_settle_s=_optional_decimal(t["listing_settle_s"], "listing_settle_s"),
                  listing_complete=t["listing_complete"],
                  cost_rounding_usd=decimal_term(t["cost_rounding_usd"], "cost_rounding_usd"),
                  termination_causes=tuple(causes))
    object.__setattr__(terms, "checked", _TERMS_CHECKED)              # the reader's marker, never copied
    return terms


# ---- the lifecycle envelope (REV4 sections 3.2 to 3.4) ----

def horizon_seconds(terms: Terms) -> int:
    """H = D + C + lambda + sigma + L, or a written H_max, or the smaller of both; missing lambda or sigma is never
    replaced by zero, and with neither form finite the bound is not proved."""
    candidates = []
    if terms.lambda_s is not None and terms.sigma_s is not None:
        lam, sigma = terms.lambda_s, terms.sigma_s
        candidates.append(_exact(lambda: Decimal(D_CLIENT + C_CLIENT) + lam + sigma + terms.l_s))
    if terms.h_max_s is not None:
        candidates.append(terms.h_max_s)
    refuse_unless(candidates, "horizon_not_finite", "neither D + C + lambda + sigma + L nor H_max is finite")
    return ceil_int(min(candidates))


def total_starts(terms: Terms, horizon_s: int) -> int:
    """N_total over the whole horizon: N_w absolute, N_w * ceil(H / w) sliding, N_w * (ceil(H / w) + 1) fixed."""
    refuse_unless(type(horizon_s) is int and horizon_s > 0, "horizon_not_finite", "H must be a positive integer")
    if terms.window_kind == "absolute":
        return terms.n_w
    refuse_unless(terms.window_kind in ("sliding", "fixed") and terms.window_s is not None,
                  "window_kind_unstated", "a windowed N_w needs its kind and its window length")
    windows = ceil_int(_exact(lambda: Decimal(horizon_s) / terms.window_s))
    return terms.n_w * (windows if terms.window_kind == "sliding" else windows + 1)


def per_attempt_seconds(terms: Terms) -> Decimal:
    """b_i - a_i <= P + S + T + L, with S and T enforced by the provider for each attempt."""
    return _exact(lambda: terms.p_s + S_STARTUP + T_EXECUTION + terms.l_s)


@dataclass(frozen=True)
class Lifecycle:
    horizon_s: int
    n_total: int
    per_attempt_s: int
    x_f_s: int
    f_cap: int
    b_f: int

    def to_record(self) -> dict:
        return {"horizon_s": self.horizon_s, "n_total": self.n_total, "per_attempt_s": self.per_attempt_s,
                "x_f_s": self.x_f_s, "f_cap": self.f_cap, "b_f": self.b_f}


def frame_cap(terms: Terms, n_total: int) -> int:
    """F_cap = floor(256 MiB / N_total) - O_ser - I_cap - G_cap; a nonpositive cap refuses before launch."""
    refuse_unless(type(n_total) is int and n_total >= 1, "term_invalid", "N_total must be a positive integer")
    cap = PER_FIT_BYTES // n_total - terms.o_ser_bytes - INPUT_CAP - OUTPUT_CAP
    refuse_unless(cap > 0, "frame_cap_nonpositive", "the per-fit byte bound leaves no frame")
    return cap


def lifecycle(terms: Terms, *, weights_length: int) -> Lifecycle:
    """The reading-A acceptance check: H finite, N_total * (P + 90 + L) <= 300, and a frame cap that admits both the
    bounded refusal frame and this fit's exact weight frame (16 + 64 KiB header bound + its exact weight bytes). The
    terms must be the strict reader's, read for the synthetic rehearsal; no US$ cap waives any of these checks."""
    require_terms(terms, REHEARSAL_PURPOSE)
    horizon = horizon_seconds(terms)
    n_total = total_starts(terms, horizon)
    x_f = ceil_int(_exact(lambda: n_total * per_attempt_seconds(terms)))
    refuse_unless(x_f <= SECONDS_CEILING, "seconds_ceiling",
                  "N_total * (P + S + T + L) exceeds the 300 aggregate billable seconds of reading A")
    cap = frame_cap(terms, n_total)
    refuse_unless(cap >= FRAME_PREFIX + HEADER_MAX, "frame_cap_too_small", "F_cap does not admit the refusal frame")
    refuse_unless(type(weights_length) is int and weights_length > 0, "term_invalid",
                  "the exact weight length must be a positive integer")
    refuse_unless(FRAME_PREFIX + HEADER_MAX + weights_length <= cap, "frame_cap_too_small",
                  "F_cap does not admit this architecture's exact weight frame")
    b_f = n_total * (cap + terms.o_ser_bytes + INPUT_CAP + OUTPUT_CAP)
    refuse_unless(b_f <= PER_FIT_BYTES, "bytes_ceiling", "the transported bytes of one fit exceed 256 MiB")
    return Lifecycle(horizon, n_total, ceil_int(per_attempt_seconds(terms)), x_f, cap, b_f)


# ---- money (REV4 section 6.2; B4) ----

def configured_usd_per_second(cloud_cfg: Mapping[str, Any]) -> Decimal:
    """The configured snapshot rate of the rehearsal function (L40S, 4 cores, 16 GiB) in USD per second.

    Numeric policy (R3 of the 1653 ruling): the YAML loader has already turned each rate into a number, and each finite,
    nonnegative number is converted through its shortest decimal representation, ``Decimal(repr(value))``. That is a
    conversion of the loaded value, not a claim about how the YAML spells it. For the current frozen snapshot the raw
    tokens (L40S ``1.95``, CPU ``0.0473``, memory ``0.008``) are pinned separately with the file's SHA-256 and agree
    with these representations. Preserving an arbitrary YAML lexeme would need a separately reviewed reader."""
    snapshot = cloud_cfg["rates_snapshot"]

    def shortest(value: Any, name: str) -> Decimal:
        refuse_unless(type(value) in (int, float) and math.isfinite(value) and value >= 0, "rate_invalid",
                      f"the configured {name} rate must be finite and nonnegative")
        return Decimal(repr(value))

    hourly = (shortest(snapshot["gpu_usd_per_hour"][REHEARSAL_GPU], "GPU")
              + REHEARSAL_CPU * shortest(snapshot["cpu_usd_per_core_hour"], "CPU")
              + REHEARSAL_MEMORY_GIB * shortest(snapshot["memory_usd_per_gib_hour"], "memory"))
    return _exact(lambda: hourly / 3600)


# F-G of the 2121 ruling: the configured snapshot rate is derived only from the reviewed, frozen configs/v4/cloud.yaml.
# A substituted mapping could lower r = max(fresh, configured), so any other bytes refuse; an amended snapshot needs a
# reviewed change of this pin.
CLOUD_CONFIG_SHA256 = "a486980717459ec9af9540f82180d3d1bb1e4ff21d5a1a6923e48aebf3a5c69b"


def pinned_configured_rate(cloud_raw: bytes) -> Decimal:
    """The configured rate from the exact bytes of the reviewed cloud.yaml, parsed as :func:`cxr_audit.config.load_yaml`
    parses the file (UTF-8, YAML safe load)."""
    refuse_unless(type(cloud_raw) is bytes and sha256_hex(cloud_raw) == CLOUD_CONFIG_SHA256, "cloud_config_unbound",
                  "the cloud configuration is not the reviewed frozen snapshot")
    import yaml  # PyYAML, as in cxr_audit.config.load_yaml; imported only here

    return configured_usd_per_second(yaml.safe_load(cloud_raw.decode("utf-8")))


@dataclass(frozen=True)
class RateEntry:
    """The fresh list rate the PI entered, in USD per second, with the UTC date it was read."""
    usd_per_s: Decimal
    observed_date: str


def rate_entry(usd_per_s: Any, observed_date: Any) -> RateEntry:
    refuse_unless(type(observed_date) is str and _DATE.fullmatch(observed_date) is not None, "rate_invalid",
                  "the rate's observation date must be YYYY-MM-DD")
    return RateEntry(decimal_term(usd_per_s, "usd_per_s"), observed_date)


def envelope_rate(entry: RateEntry, configured_usd_per_s: Decimal, *, launch_date: str) -> Decimal:
    """r = max(the fresh list rate, the configured snapshot rate); a rate older than the launch day refuses."""
    refuse_unless(type(launch_date) is str and _DATE.fullmatch(launch_date) is not None, "rate_invalid",
                  "the launch date must be YYYY-MM-DD")
    refuse_unless(entry.observed_date == launch_date, "rate_stale", "the list rate was not read on the launch day")
    return max(entry.usd_per_s, configured_usd_per_s)


@dataclass(frozen=True)
class Envelope:
    fit: str
    basis: Mapping[str, Any]            # Terms.basis_record() of the terms it was derived from (R-b)
    lifecycle: Lifecycle
    rate_usd_per_s: Decimal
    compute_usd: Decimal
    egress_usd: Decimal
    retention_usd: Decimal
    other_fees_usd: Decimal
    total_usd: Decimal

    def to_record(self) -> dict:
        money = {"rate_usd_per_s": self.rate_usd_per_s, "compute_usd": self.compute_usd, "egress_usd": self.egress_usd,
                 "retention_usd": self.retention_usd, "other_fees_usd": self.other_fees_usd,
                 "total_usd": self.total_usd}
        return {"fit": self.fit, **dict(self.basis), **self.lifecycle.to_record(),
                **{name: format(value, "f") for name, value in money.items()}}    # never exponent form


def fit_envelope(fit: str, terms: Terms, rate_usd_per_s: Decimal, *, weights_length: int) -> Envelope:
    """X_f * r + E_f + B_ret,f + other fees, each term rounded up to 6 decimal places of a US dollar; the total must
    stay within the US$2.50 cap per fit (R-a), in addition to the 300 seconds and the byte bounds."""
    refuse_unless(fit in FITS, "fit_invalid", "the fit must be convnext_tiny or resnet50")
    refuse_unless(type(rate_usd_per_s) is Decimal and rate_usd_per_s.is_finite() and rate_usd_per_s > 0,
                  "rate_invalid", "the rate must be a finite, positive Decimal")
    life = lifecycle(terms, weights_length=weights_length)
    compute = ceil_usd(_exact(lambda: life.x_f_s * rate_usd_per_s))
    egress = ceil_usd(_exact(lambda: Decimal(life.b_f) / GIB * terms.egress_usd_per_gib))
    retention, other = ceil_usd(terms.retention_usd), ceil_usd(terms.other_fees_usd)
    total = _exact(lambda: compute + egress + retention + other)
    refuse_unless(total <= FIT_USD_CAP, "fit_usd_cap", "the fit's envelope exceeds the US$2.50 cap per fit")
    return Envelope(fit, MappingProxyType(terms.basis_record()), life, rate_usd_per_s, compute, egress, retention,
                    other, total)


def _money(values: Sequence[Decimal], name: str) -> Decimal:
    refuse_unless(all(type(v) is Decimal and v.is_finite() and v >= 0 for v in values), "money_invalid",
                  f"every {name} must be a finite, nonnegative Decimal")
    return _exact(lambda: sum(values, Decimal(0)))


def ceiling_check(*, closed_actual_usd: Sequence[Decimal], unclosed_envelope_usd: Sequence[Decimal],
                  new_envelope: Envelope, total_bytes: Sequence[int]) -> Decimal:
    """U = actual charges of the closed fits (an orphan's included) + envelopes of the unclosed fits + the new
    envelope <= US$5.00 exactly, the new envelope <= US$2.50, and the transported bytes of both fits <= 512 MiB.
    Returns U."""
    parts = (_money(closed_actual_usd, "actual charge"), _money(unclosed_envelope_usd, "unclosed envelope"),
             _money([new_envelope.total_usd], "envelope"))
    u = _exact(lambda: sum(parts, Decimal(0)))
    refuse_unless(new_envelope.total_usd <= FIT_USD_CAP, "fit_usd_cap", "the fit's envelope exceeds US$2.50")
    refuse_unless(u <= USD_CEILING, "usd_ceiling", "the rehearsal total would exceed US$5.00")
    refuse_unless(all(type(b) is int and b >= 0 for b in total_bytes)
                  and sum(total_bytes) + new_envelope.lifecycle.b_f <= TOTAL_BYTES, "bytes_ceiling",
                  "the transported bytes of both fits would exceed 512 MiB")
    return u


def after_fit_check(*, billed_seconds: Decimal, actual_total_usd: Decimal) -> None:
    """After each fit: the inventory's billed seconds <= 300 and the fit's actual total <= US$2.50, or a terminal
    breach. The admitted envelope (F-A) and the run's US$5.00 are checked beside it, never replaced by it."""
    refuse_unless(type(billed_seconds) is Decimal and billed_seconds.is_finite() and billed_seconds >= 0,
                  "money_invalid", "billed seconds must be a finite, nonnegative Decimal")
    refuse_unless(billed_seconds <= SECONDS_CEILING, "envelope_breach", "the fit billed more than 300 seconds")
    refuse_unless(_money([actual_total_usd], "actual total") <= FIT_USD_CAP, "envelope_breach",
                  "the fit's actual total exceeds US$2.50")


# ---- the M-4 assumption report (REV5 D-4) ----

ASSUMPTION_REPORT_SCHEMA = "cxr_audit.rehearsal_assumption_report/1"
HELD, NOT_HELD, NOT_OBSERVABLE, NOT_ASSUMED = "HELD", "NOT_HELD", "NOT_OBSERVABLE", "NOT_ASSUMED"
_UPPER_BOUNDS = frozenset({"n_w", "p_s", "l_s", "sigma_s", "lambda_s", "h_max_s", "o_ser_bytes", "egress_usd_per_gib",
                           "retention_usd", "other_fees_usd", "inventory_settle_s", "listing_settle_s",
                           "cost_rounding_usd"})
_INTEGER_TERMS = frozenset({"n_w", "o_ser_bytes"})
_BOOLEAN_TERMS = frozenset({"inventory_complete", "listing_complete", "timeouts_enforced_per_attempt"})
_REQUIRED_TRUE = frozenset({"inventory_complete", "timeouts_enforced_per_attempt"})   # read_terms admits only true


def _assumed(terms: Terms, name: str) -> Any:
    return True if name in _REQUIRED_TRUE else getattr(terms, name)


def _text(value: Any) -> Any:
    if type(value) is Decimal:
        return format(value, "f")
    return list(value) if type(value) is tuple else value


def _status(name: str, assumed: Any, observed: Any) -> str:
    """HELD or NOT_HELD for one observed term. Bounds hold when the observation is at most the assumption; a boolean
    assumed true holds only when observed true; a kind, a window or a cause list holds only within the assumption."""
    if name in _UPPER_BOUNDS:
        value = (count_term(observed, name, minimum=0, maximum=10**12) if name in _INTEGER_TERMS
                 else decimal_term(observed, name))
        return NOT_ASSUMED if assumed is None else (HELD if value <= assumed else NOT_HELD)
    if name in _BOOLEAN_TERMS:
        refuse_unless(type(observed) is bool, "observation_invalid", f"the observed {name} must be a boolean")
        return HELD if observed or not assumed else NOT_HELD
    if name == "termination_causes":
        refuse_unless(type(observed) is list and all(type(c) is str and _CAUSE.fullmatch(c) is not None
                                                     for c in observed), "observation_invalid",
                      "the observed causes must be a list of cause codes")
        return HELD if set(observed) <= set(assumed) else NOT_HELD
    if name == "window_kind":
        refuse_unless(observed in WINDOW_KINDS, "observation_invalid", "the observed window kind is not a kind")
        return HELD if observed == assumed else NOT_HELD
    value = decimal_term(observed, name)                              # window_s
    return NOT_ASSUMED if assumed is None else (HELD if value == assumed else NOT_HELD)


def assumption_report(terms: Terms, observations: Mapping[str, Any]) -> dict:
    """One row per ASSUMED term: the assumption, what the captured evidence shows and HELD, NOT_HELD or
    NOT_OBSERVABLE. Each observation is ``{"observed": value, "evidence_sha256": hex}`` and must name the exact
    evidence it rests on; a term without one stays NOT_OBSERVABLE, never proved. Any NOT_HELD row makes the report
    terminal (``provider_terms_contradicted``). The rows feed the study-wave decision and never become provider
    terms."""
    require_terms(terms, REHEARSAL_PURPOSE)
    refuse_unless(terms.basis == BASIS_M4, "terms_basis_invalid", "only the M-4 basis has assumed terms to report")
    refuse_unless(isinstance(observations, Mapping) and set(observations) <= TERM_FIELDS, "observation_invalid",
                  "every observation names an assumed term")
    rows = []
    for name in sorted(TERM_FIELDS):
        assumed = _assumed(terms, name)
        row = {"term": name, "assumed": _text(assumed), "observed": None, "evidence_sha256": None,
               "status": NOT_OBSERVABLE}
        if name in observations:
            item = observations[name]
            refuse_unless(isinstance(item, Mapping) and set(item) == {"observed", "evidence_sha256"}
                          and type(item["evidence_sha256"]) is str
                          and _HEX64.fullmatch(item["evidence_sha256"]) is not None, "observation_invalid",
                          "an observation is its observed value and the SHA-256 of its exact evidence")
            try:
                status = _status(name, assumed, item["observed"])
            except RehearsalRefusal:
                raise RehearsalRefusal("observation_invalid",
                                       f"the observed {name} is not of its term's type") from None
            row.update(observed=_text(item["observed"]), evidence_sha256=item["evidence_sha256"], status=status)
        rows.append(row)
    contradicted = any(row["status"] == NOT_HELD for row in rows)
    return {"schema": ASSUMPTION_REPORT_SCHEMA, **terms.basis_record(), "rows": rows,
            "terminal": "provider_terms_contradicted" if contradicted else None, "note": M4_NOTE}


# ---- the legacy ledger representation (B4: never under-reserve) ----

def ledger_reservation(exact_usd: Decimal) -> str:
    """The exact Decimal amount rounded up to the ledger's 4 decimal places, as the string to store."""
    refuse_unless(type(exact_usd) is Decimal and exact_usd.is_finite() and exact_usd >= 0, "money_invalid",
                  "the reservation must be a finite, nonnegative Decimal")
    return str(exact_usd.quantize(LEDGER_PLACES, rounding=ROUND_CEILING))


def stored_reservation_covers(stored: Any, exact_usd: Decimal) -> None:
    """Re-read check of the stored ledger amount: it must parse exactly and be at least the exact amount."""
    refuse_unless(type(stored) is str and _DECIMAL.fullmatch(stored) is not None, "ledger_reservation_short",
                  "the stored projected_usd is not a decimal string")
    refuse_unless(Decimal(stored) >= exact_usd, "ledger_reservation_short",
                  "the stored reservation is below the exact Decimal envelope")
