"""Two-fit rehearsal authority: the checked context, the evidence boundaries, every authoritative journal state and
the writers that need one.

Rulings: R1 of ``reviews/20261024-1653_Codex_integrator_to_Stream2_rehearsal_e0e22c1_SOURCE_AND_D1_D9_RULINGS.md``;
N-1 and N-4 of ``requests/20261024-1714_Codex_integrator_to_Stream2_C1_C2_N1_N4_and_NO_REPLAY_RULINGS.md``; E1 to E5
and sections 1 to 5 of ``requests/20261024-1729_Codex_integrator_to_Stream2_successor_AUTHORITY_SCHEMA_LOCK_RULINGS.md``;
F-A to F-G of ``reviews/20261024-2121_Codex_integrator_to_Stream2_c4115f4_SOURCE_AUTHOR_AND_SUCCESSOR_RULINGS.md``; F-H,
F-I and C-1 of ``requests/20261024-2252_Codex_integrator_to_Stream2_59344cd_F_H_F_I_BOUNDED_SUCCESSOR_ALLOCATION.md``;
R6-1 to R6-6 of ``reviews/20261026_REV6_limited_closure_Codex_integrator_CONTRACT_RULINGS.md`` with C-1 to C-5 and N-1
to N-5 of ``reviews/20261026_REV6_1_and_peer_C1_C5_Codex_integrator_ADDENDUM.md``; R6-S1 to R6-S7 of
``reviews/20261026_78ca1f3_REV6_Codex_integrator_OTHER_VENDOR_SOURCE_AUTHOR_review.md`` and
``reviews/20261026_78ca1f3_REV6_Codex_integrator_PEER_DISPOSITION_ADDENDUM.md``; R62-1 and R62-2 of
``reviews/20261026_f2939684_REV62_Codex_integrator_OTHER_VENDOR_SOURCE_AUTHOR_review.md`` and G-1 of
``requests/20261026-1451_Codex_integrator_to_Stream2_F2939684_CONSOLIDATED_R62_1_R62_2_G1_RULING.md``.

* **No file name confers anything.** :func:`authorize` reads every final record once through the strict reader,
  parses it, checks its exact schema, run and fit, and binds it to the exact bytes of its predecessors. The journal
  scan only places files; each authority here is granted from validated content or withheld with a stable reason.
* **A checked context.** :class:`FitContext` is built only by :func:`fit_context`, from the exact evidence bytes of the
  pinned terms record, the reviewed cloud configuration (F-G), the PI's go-ahead, the L1 ledger row, the accepted source
  and the PI's fresh rate entry. The envelope (H, N_total, X_f, F_cap, E_f and r) is derived here with the exact
  arithmetic of :mod:`cxr_audit.cloud.rehearsal_terms`, never copied from a caller. The accepted source is kept as its
  Git object ID and, separately, as the SHA-256 of the evidence bytes that named it. Only the builder sets the checked
  marker; a copy made with ``dataclasses.replace`` is unchecked (F-C).
* **Per-fit money (F-A).** Cost authority needs the fit's actual charges within its admitted envelope: billed seconds
  within X_f, compute within X_f * r plus the stated rounding, egress, retention and other fees each within their
  bound, and the total within the envelope, with no rounding allowance; the fit's US$2.50 cap and the run-wide US$5
  check (PI1857 M-6, R-a) are kept beside it and never replace it.
* **Terms basis (R-b).** The terms are read for the synthetic rehearsal purpose only, and J0 (schema /2) binds their
  schema, basis, purpose and, under M-4, the PI FINAL authority, so every later record that binds J0 binds them too.
* **Unavailable by default.** :class:`CheckedInputs` (local evidence and the trusted clock) and :class:`ProviderReaders`
  (provider formats that Modal has not stated) hold no function unless a caller supplies one, and increment 1 ships
  none for production, so every authority that needs a missing one is withheld as ``authority_unavailable``. A
  boundary interprets only the bounded bytes it is given; one that raises or returns another type grants nothing.
* **Time.** A raw digest proves no observation time. The capture boundary states when a trusted collector captured a
  journal file's exact bytes and in which order. The App-list reads must be Z_list apart; the inventory reads must
  follow J8 by Z, lie after t0 + H and be Z apart; the cost record must follow the last charged end and the retention
  closure; a closure must lie after t0 + H by the trusted clock and is never future-dated.
* **Branches.** A gap withholds publication, an outcome, verified closure and submission. A validated identity (J2,
  or a recovered App lookup) still supports the bounded safety stop and accounting under a gap. J1 is never part of the
  identity (F-B), and accounting reads the delivering marker from J3 and its saved frame, not from the publication
  receipts (N-3).
* **Stop observations (F-F).** Every capture receipt names the journal entry and the SHA-256 of the bytes it captured.
  Each stop intent follows J0 and the previous round, each present stop raw follows its own intent, and J8 follows the
  last raw.
* **Capture receipts (C-1).** The capture boundary must return the original observation a trusted collector persisted
  at capture time, retrieved independently of the journal and bound to the exact entry name, SHA-256, capture time and
  order. It must never mint a receipt by hashing the bytes the authority hands it and adding the lookup time: those
  bytes are passed only so that the name and digest equality checked here has something to bind, never as a source
  of the receipt. One boundary is one capture-sequence domain, so no collector ID is needed, and a self-asserted one
  would confer nothing. No production collector exists; without one, every authority that needs a capture is
  ``authority_unavailable``.
* **Bounded frames (F-H).** Both scans of :func:`authorize` are bounded by the context's exact F_cap. The authority
  and :func:`validate_received` decide J3's recorded length against that F_cap before reading, keep only a received
  frame within it, and stream an over-cap frame's identity and digest without keeping it. The publication re-read is
  bounded by the bytes just written.
* **The limited path (PI D6-Q-OBS B; R6-1 to R6-6, C-1 to C-5).** :func:`limited_preflight` validates the window,
  operator, allocation, the PI's fresh US$0 cash-limit attestation, the accounting view and (for the second fit) the
  first fit's limited closure and fresh read before L1, and returns the exact pre-L1 admission record to persist before
  the reservation. After a durable L1, :func:`fit_context` re-reads that record, re-hashes the inputs fixed at L1 and
  compares them with it, checks the window at the L1 time and at t0 and the allocation, and J0 (schema /3,
  ``limited_b`` only) binds exactly it, kept as its immutable bytes; in process and in a recovery it binds it only
  through the reservation's pin. :func:`limited_use_check` re-reads at use what may change after L1 (the pin, the
  allocation, the credit entry and attestation, the accounting view as the admitted basis plus exactly this
  reservation, and the first fit's current reads and state), and :func:`limited_submission_check` runs it, then
  anchors one final trusted time after every delaying read and checks the window and the attestation at that time
  (R62-2). The first fit's state is current only as freshly derived through the trusted ``prior_state`` boundary,
  never as a saved :class:`Authority` (R62-1). These are generated predicates: the atomic guard-and-reservation writer
  and the operational client's immediate submission binding are unavailable. A /3
  fit never reaches the strict ``accounted``, ``retention``, ``cost`` or ``closed`` grants, and a /2 fit never reaches
  ``closed_limited`` or ``post_closure``. Its captures come only from the validated prefix of the fit's chained receipt
  log through the trusted ``capture_log`` boundary; a fault after the prefix holds closure and every advancement
  (R6-S5). Its PI reads come only from the ``pi_reads`` boundary, which returns the complete accepted read set. The
  stop and the bounded safety stop never depend on the window, reads, accounting or closure; they need captures in the
  validated prefix. When the live reservation pin or allocation fails or changes after L1, :func:`stop_context`
  rebuilds a stop-only context of an already placed and captured J0 /3 from the bytes fixed at L1, which grants only
  J0, the identity and the stop and which no writer, use, submission or advancement accepts (G-1).
* **Snapshots.** An :class:`Authority` names every entry it rests on (SHA-256, or the identity of a frame or output
  file). It is computed afresh for every writer, under that writer's own lock, and never cached; a journal that changes
  during :func:`authorize` withholds everything, in the returned grants and in every writer that uses the same
  computation (R6-S1).
"""
from __future__ import annotations

import datetime
import json
import os
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal, localcontext
from pathlib import Path
from types import MappingProxyType
from typing import Any

from cxr_audit.cloud.rehearsal_frame import (
    MARKER_PREFIX,
    VerifiedFrame,
    output_names,
    sidecar,
    verify_outputs,
)
from cxr_audit.cloud.rehearsal_inventory import (
    BillingMapping,
    expected_for,
    inventory_record,
    marker_lines_from,
    reconcile_cost,
)
from cxr_audit.cloud.rehearsal_journal import (
    APP_LOOKUP,
    FILES,
    NO_CLOSURE_OUTCOMES,
    OUTPUTS,
    PUBLICATION_STATE,
    RECEIVED,
    REFUSED,
    SCHEMAS,
    JournalState,
    check_j1,
    check_j3,
    check_j3v,
    check_j5,
    check_j6,
    content_ok,
    expected_outputs,
    frame_validation,
    matches_identity,
    numbered_name,
    publication_state,
    scan,
)
from cxr_audit.cloud.rehearsal_limited import (
    ACCEPTANCE,
    BREACH,
    INDETERMINATE,
    PRE_FIT2_CREDIT,
    AccountingTail,
    Allocation,
    CaptureChain,
    PiRead,
    PiWindow,
    acceptance_authority,
    allocation_check,
    cash_attestation,
    closure_record,
    effective_view,
    guard,
    guard_policy,
    liability,
    money_check,
    observed_attempts,
    operator_binding,
    post_closure_record,
    prior_binding,
    read_capture_chain,
    read_pi_reads,
    reservation,
    reserved_view_check,
    tail_record,
    window_check,
)
from cxr_audit.cloud.rehearsal_release import FRESHNESS_S
from cxr_audit.cloud.rehearsal_store import (
    APP_NAME,
    WAVE_ID,
    FitPaths,
    GoAhead,
    LockHandle,
    fit_rows,
    json_exclusive,
    mkdir_exclusive,
    raw_exclusive,
    read_final,
    require_lock,
)
from cxr_audit.cloud.rehearsal_terms import (
    BASIS_M4,
    C_CLIENT,
    CLOUD_CONFIG_SHA256,
    D_CLIENT,
    FIT_USD_CAP,
    FITS,
    HEADER_MAX,
    INPUT_CAP,
    OUTPUT_CAP,
    PER_FIT_BYTES,
    PROVIDER_CLOCK_TOLERANCE_S,
    RECORD_MAX,
    REHEARSAL_PURPOSE,
    S_STARTUP,
    SECONDS_CEILING,
    T_EXECUTION,
    TOTAL_BYTES,
    USD_CEILING,
    Envelope,
    Lifecycle,
    RateEntry,
    RehearsalRefusal,
    Terms,
    assumption_report,
    canonical_bytes,
    ceil_int,
    check_run_fit,
    decimal_term,
    envelope_rate,
    fit_envelope,
    parse_strict,
    pinned_configured_rate,
    read_terms,
    refuse_unless,
    sha256_hex,
    stored_reservation_covers,
    utc_seconds,
)

J0_SCHEMA = SCHEMAS["J0"]
J0_LIMITED_SCHEMA = SCHEMAS["J0L"]
ADMISSION_SCHEMA = "cxr_audit.rehearsal_limited_admission/1"     # the durable pre-L1 authority record (C-4)
ADMISSION_FIELDS = frozenset({"schema", "run_id", "fit", "checked_utc", "evidence", "envelope_total_usd", "limited",
                              "guard"})
ADMISSION_MAX = 16 * 2**10
RECORD_SCHEMAS = {"J1": SCHEMAS["J1"], "J2": "cxr_audit.rehearsal_app/1",
                  "LOOKUP": "cxr_audit.rehearsal_app_lookup/1", "J7I": "cxr_audit.rehearsal_stop_intent/1",
                  "J8": "cxr_audit.rehearsal_stopped/1", "J8U": "cxr_audit.rehearsal_stop_unproved/1",
                  "J9": "cxr_audit.rehearsal_inventory_proof/1", "J10": "cxr_audit.rehearsal_retention/1",
                  "J11": "cxr_audit.rehearsal_cost_proof/2", "J12": "cxr_audit.rehearsal_closure/2",
                  "LIST": "cxr_audit.rehearsal_journal_listing/1", "OBS": "cxr_audit.rehearsal_recovery_observation/1",
                  "PUB": "cxr_audit.rehearsal_publication_state/2"}
FIELDS = {"J2": frozenset({"j0_sha256", "app_name", "app_id"}),
          "LOOKUP": frozenset({"j0_sha256", "kind", "app_id", "reads"}),
          "J7I": frozenset({"round", "app_id", "identity_sha256", "branch", "outcome_sha256"}),
          "J8": frozenset({"round", "intent_sha256", "raw_sha256", "app_id", "identity_sha256"}),
          "J8U": frozenset({"intents", "raws", "reason"}),
          "J9": frozenset({"j8_sha256", "reads", "streams", "marker_lines", "core"}),
          "J10": frozenset({"j9_sha256", "items"}),
          "J11": frozenset({"j9_sha256", "j10_sha256", "evidence", "run_ledger", "core"}),
          "J12": frozenset({"j0_sha256", "j6_sha256", "j8_sha256", "j9_sha256", "j10_sha256", "j11_sha256",
                            "reconciled", "utc", "terms"}),
          "LIST": frozenset({"n", "files", "partials"}), "OBS": frozenset({"n", "note", "refs"}),
          "PUB": frozenset({"j6_sha256", "outputs", "partials"})}
# REV3 section 7.1: every item retained or charged for a fit, each closed by a deletion receipt or a passed end.
RETENTION_ITEMS = ("undelivered_result", "nondelivering_result", "input_payload", "mounted_source", "image_load",
                   "logs_and_app_record", "provider_buffers", "egress")
CLOSED_BY = ("deletion_receipt", "retention_end_passed")
STOP_BRANCHES = ("after_outcome", "safety")
PUBLICATION_VALUES = ("absent", "present_digest_equal", "present_different")
GRANTS = ("j0", "identity", "publication", "outcome", "stopped", "accounted", "retention", "cost", "closed")
LIMITED_GRANTS = ("closed_limited", "post_closure")         # R6-4: separate from, and never satisfying, the strict ones
# F-A: each PI-entered charge item and the envelope bound it is held to (REV3 section 6.2); any other item is unmapped.
COST_ITEMS = {"compute": "compute_usd", "egress": "egress_usd", "retention": "retention_usd",
              "other_fees": "other_fees_usd"}
_COMMIT = re.compile(r"[0-9a-f]{40}")
_PROVIDER_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}")
_HEX64 = re.compile(r"[0-9a-f]{64}")


def _hex64(value: Any) -> bool:
    return type(value) is str and _HEX64.fullmatch(value) is not None


def _provider_id(value: Any) -> bool:
    return type(value) is str and _PROVIDER_ID.fullmatch(value) is not None


def _names(value: Any) -> bool:
    return type(value) is list and all(type(item) is str and 0 < len(item) <= 255 for item in value)


def _utc(seconds: int) -> str:
    return datetime.datetime.fromtimestamp(seconds, datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _same(a: Any, b: Any) -> bool:
    return canonical_bytes(a, newline=False) == canonical_bytes(b, newline=False)


def _number(value: Any, n: int) -> bool:
    """F-E: a JSON counter is exactly the integer ``n``; ``true`` is not 1."""
    return type(value) is int and value == n


# ---- the boundaries (E3; 1729 sections 1 and 3) ----

@dataclass(frozen=True)
class LedgerRow:
    """The L1 ``wave_submitted`` row as the checked-input boundary re-read it."""
    run_id: str
    wave_id: str
    app_name: str
    projected_usd: str
    recorded_utc: str


@dataclass(frozen=True)
class ReconciledRow:
    """The ledger's ``wave_reconciled`` row, appended after J11 (REV3 section 6.3), as the boundary re-read it."""
    run_id: str
    wave_id: str
    actual_usd: str
    recorded_utc: str


@dataclass(frozen=True)
class Capture:
    """A trusted collector's receipt for one journal entry: the entry's name, the SHA-256 of the exact bytes captured,
    the capture time in UTC seconds and the capture order. It is the original observation the collector persisted when
    it captured the entry, retrieved independently and never derived from the bytes the authority presents or from the
    time of the lookup (C-1). A receipt for another name or other bytes binds nothing."""
    utc_s: int
    sequence: int
    name: str
    sha256: str


@dataclass(frozen=True)
class CostEvidence:
    """The PI-entered, itemized actual charges of the fit (decimal strings) and when they were recorded."""
    items: Mapping[str, str]
    recorded_utc: str


@dataclass(frozen=True)
class RunMoney:
    """The run's other fits: the actual charges of the closed ones and the outstanding charges or reservations of the
    unclosed ones (decimal strings). This fit is in neither, so nothing is counted twice."""
    prior_actual_usd: tuple[str, ...]
    outstanding_usd: tuple[str, ...]


@dataclass(frozen=True)
class AppMatch:
    app_id: str
    app_name: str
    created_utc: str


@dataclass(frozen=True)
class StopProof:
    app_id: str
    stopped: bool


@dataclass(frozen=True)
class RetentionProof:
    item: str
    closed_by: str
    end_utc: str | None


@dataclass(frozen=True)
class CheckedInputs:
    """The validated-input boundary over local evidence. Each function interprets only the exact bytes it is given;
    ``clock`` is the trusted wall clock. ``capture(name, raw)`` returns the collector's persisted capture-time
    :class:`Capture` for the entry ``name``; ``raw`` is the entry's bytes as the authority holds them, passed only for the
    equality check, never as the source of the receipt (C-1). None is supplied for production in increment 1."""
    go_ahead: Callable[[bytes], GoAhead] | None = None
    ledger_row: Callable[[bytes], LedgerRow] | None = None
    accepted_source: Callable[[bytes], str] | None = None
    rate: Callable[[bytes], RateEntry] | None = None
    capture: Callable[[str, bytes], Capture] | None = None
    clock: Callable[[], int] | None = None
    cost: Callable[[bytes], CostEvidence] | None = None
    run_money: Callable[[bytes], RunMoney] | None = None
    reconciled_row: Callable[[bytes], ReconciledRow] | None = None
    # The limited path (R6-2 to R6-5, C-3, C-4, N-5): the PI-confirmed window, the one authorized allocation, the
    # complete accounting view with the PI's cash-limit attestation, the complete accepted PI read set
    # ``pi_reads(run_id, fit)`` as exact bytes and their integrator-supplied pins ``read_pins(run_id, fit)``, the
    # trusted collector's capture log ``capture_log()`` as byte chunks, and the reservation's pin of its pre-L1
    # admission record ``admission_pin(ledger_row_raw)`` for a recovery. None is supplied for production.
    window: Callable[[bytes], PiWindow] | None = None
    allocation: Callable[[], Allocation] | None = None
    accounting: Callable[[], AccountingTail] | None = None
    pi_reads: Callable[[str, str], tuple] | None = None
    read_pins: Callable[[str, str], tuple] | None = None
    capture_log: Callable[[], Any] | None = None
    admission_pin: Callable[[bytes], str] | None = None
    # R62-1: the trusted current-state boundary of the first fit. ``prior_state(run_id, fit)`` returns that fit's
    # :class:`Authority` derived now by :func:`authorize` from its current journal, capture log and reads, never a saved
    # one. None is supplied for production: the second fit's advancement then holds.
    prior_state: Callable[[str, str], Authority] | None = None


@dataclass(frozen=True)
class ProviderReaders:
    """The interpretation boundary for provider formats Modal has not stated (Q-M9, Q-M10). ``app_list`` returns a
    tuple of :class:`AppMatch`; ``inventory`` maps one raw read to the normalized read bytes; ``billing`` is the Q-M9
    mapping. None is supplied for production in increment 1."""
    app_list: Callable[[bytes, str, str], tuple] | None = None
    stopped: Callable[[bytes, str], StopProof] | None = None
    inventory: Callable[[bytes], bytes] | None = None
    retention: Callable[[bytes, str], RetentionProof] | None = None
    billing: BillingMapping | None = None


def _boundary(holder: Any, name: str, kind: type, *args: Any) -> Any:
    function = getattr(holder, name, None)
    refuse_unless(function is not None, "authority_unavailable", f"no checked {name} boundary is available")
    try:
        result = function(*args)
    except Exception:  # noqa: BLE001 - a boundary that raises grants nothing; its text is never echoed
        raise RehearsalRefusal("boundary_failed", f"the {name} boundary failed") from None
    refuse_unless(type(result) is kind, "boundary_invalid", f"the {name} boundary returned another type")
    return result


def _strings(*values: Any) -> bool:
    return all(type(value) is str for value in values)


# ---- the checked context (1729 section 1) ----

_CHECKED = object()
_STOP_ONLY = object()     # G-1: the marker of :func:`stop_context` and of the stop-only authority it yields
STOP_GRANTS = ("j0", "identity", "stopped")


@dataclass(frozen=True)
class FitContext:
    """The independently checked inputs of one fit. Build it only with :func:`fit_context`."""
    run_id: str
    fit: str
    wave_id: str
    app_name: str
    t0_utc: str
    terms: Terms
    envelope: Envelope
    weights_length: int
    evidence: Mapping[str, str]       # SHA-256 of each exact evidence: terms, cloud configuration, go-ahead, L1 row,
                                      # rate entry and accepted source
    accepted_commit: str              # the accepted source's 40-hex Git object ID, never relabelled as a SHA-256
    ledger_recorded_utc: str
    # limited_b (R6-4, R6-S2): the exact checked pre-L1 admission record, kept as its immutable bytes; every derivation
    # parses it afresh. None for the strict J0 /2.
    admission_raw: bytes | None = None
    # Set only by fit_context. Not an init field, so dataclasses.replace yields an unchecked copy (F-C).
    checked: object = field(default=None, init=False, repr=False, compare=False)

    @property
    def lifecycle(self) -> Lifecycle:
        return self.envelope.lifecycle

    @property
    def acceptance(self) -> str:
        return "strict" if self.admission_raw is None else ACCEPTANCE

    def admission_record(self) -> dict | None:
        """A detached copy of the checked admission record; mutating it never changes this context's authority."""
        return None if self.admission_raw is None else json.loads(self.admission_raw)

    @property
    def limited(self) -> dict | None:
        """A detached copy of J0 /3's ``limited`` block, parsed afresh from the admission bytes (R6-S2)."""
        record = self.admission_record()
        return None if record is None else record["limited"]

    @property
    def t0_s(self) -> int:
        return utc_seconds(self.t0_utc, "t0")

    def j0_record(self) -> dict:
        t = self.terms

        def text(value: Decimal | None) -> str | None:
            return None if value is None else format(value, "f")

        return {"schema": J0_SCHEMA, "run_id": self.run_id, "fit": self.fit, "wave_id": self.wave_id,
                "app_name": self.app_name, "t0_utc": self.t0_utc, "not_after_utc": _utc(self.t0_s + D_CLIENT),
                "constants": {"s_startup": S_STARTUP, "t_execution": T_EXECUTION, "d_client": D_CLIENT,
                              "c_client": C_CLIENT, "seconds_ceiling": SECONDS_CEILING,
                              "usd_ceiling": format(USD_CEILING, "f"), "fit_usd_cap": format(FIT_USD_CAP, "f"),
                              "per_fit_bytes": PER_FIT_BYTES,
                              "total_bytes": TOTAL_BYTES, "input_cap": INPUT_CAP, "output_cap": OUTPUT_CAP,
                              "header_max": HEADER_MAX},
                "terms": {**t.basis_record(), "n_w": t.n_w, "window_kind": t.window_kind,
                          "window_s": text(t.window_s), "p_s": text(t.p_s), "l_s": text(t.l_s),
                          "sigma_s": text(t.sigma_s),
                          "lambda_s": text(t.lambda_s), "h_max_s": text(t.h_max_s)},
                "envelope": self.envelope.to_record(), "weights_length": self.weights_length,
                "evidence": dict(self.evidence), "accepted_commit": self.accepted_commit,
                **({} if self.admission_raw is None else {"schema": J0_LIMITED_SCHEMA, "limited": self.limited})}

    def j0_bytes(self) -> bytes:
        return canonical_bytes(self.j0_record(), newline=True)


def _go_ahead_wave(inputs: CheckedInputs, go_ahead_raw: bytes, run_id: str, fit: str) -> tuple[str, str]:
    go = _boundary(inputs, "go_ahead", GoAhead, go_ahead_raw)
    refuse_unless(go.run_id == run_id and isinstance(go.waves, Mapping) and fit in go.waves, "go_ahead_missing",
                  "the go-ahead does not name this run and fit")
    wave = go.waves[fit]
    refuse_unless(type(wave) is tuple and len(wave) == 2 and _strings(*wave), "go_ahead_invalid",
                  "the go-ahead's wave is not a wave ID and an App name")
    wave_id, app_name = wave
    wave_match, app_match = WAVE_ID.fullmatch(wave_id), APP_NAME.fullmatch(app_name)
    refuse_unless(wave_match is not None and app_match is not None and wave_match.group(2) == app_match.group(2) == fit,
                  "go_ahead_invalid", "the go-ahead's wave ID or App name is not this fit's")
    return wave_id, app_name


def fit_context(*, run_id: str, fit: str, t0_utc: str, weights_length: int, cloud_raw: bytes, terms_raw: bytes,
                terms_sha256: str, go_ahead_raw: bytes, ledger_row_raw: bytes, source_raw: bytes, rate_raw: bytes,
                inputs: CheckedInputs, admission: LimitedAdmission | None = None, admission_raw: bytes | None = None,
                window_raw: bytes | None = None) -> FitContext:
    """The fit's full context from exact evidence. Every value is checked or derived here; a missing boundary refuses.
    The exact weight length is bound later to the verified frame (F-D): a weights frame of another length is refused.

    For limited_b (R6-4, C-4, C-5, R6-S7), ``admission_raw`` is the durable pre-L1 admission record as re-read after
    L1. In process it must be the record :func:`limited_preflight` built (``admission``), and on every path the record
    the reservation pins (the ``admission_pin`` boundary); without the pin the fit is held, never presumed limited_b.
    Every input is re-hashed and must equal the record; the window is checked at the L1 row's time and at t0, the PI's
    cash-limit attestation must still be fresh at L1, and the allocation boundary must still return the admitted
    allocation and M-5 pin. J0 /3 then binds exactly that record, kept as its bytes (R6-S2). The pin and the allocation
    are live reads that may change or fail after L1 (G-1): when they do, this full context is not rebuilt, and only
    :func:`stop_context` rebuilds the stop-only context of an already placed and captured J0 /3. The other checks of
    values that may change after L1 are :func:`limited_use_check`'s."""
    return _context(run_id=run_id, fit=fit, t0_utc=t0_utc, weights_length=weights_length, cloud_raw=cloud_raw,
                    terms_raw=terms_raw, terms_sha256=terms_sha256, go_ahead_raw=go_ahead_raw,
                    ledger_row_raw=ledger_row_raw, source_raw=source_raw, rate_raw=rate_raw, inputs=inputs,
                    admission=admission, admission_raw=admission_raw, window_raw=window_raw, live=True)


def stop_context(*, run_id: str, fit: str, t0_utc: str, weights_length: int, cloud_raw: bytes, terms_raw: bytes,
                 terms_sha256: str, go_ahead_raw: bytes, ledger_row_raw: bytes, source_raw: bytes, rate_raw: bytes,
                 inputs: CheckedInputs, admission_raw: bytes, window_raw: bytes) -> FitContext:
    """G-1: the stop-only recovery context of a limited_b fit whose J0 /3 is already placed and captured, rebuilt from
    the bytes fixed at L1 alone: the durable admission record, the L1 row and the other evidence J0 /3 binds, checked
    exactly as :func:`fit_context` checks them, with no read of the live ``admission_pin``, ``allocation``,
    ``accounting``, ``pi_reads``, ``read_pins`` or ``prior_state`` boundaries. Its J0 /3 bytes are the original ones,
    so it authorizes nothing unless the placed J0 equals them and its receipt is in the trusted capture log's validated
    prefix; before a genuine J0 is placed and captured there is no stop-only fallback.

    The builder's own marker makes it stop-only: :func:`authorize` grants from it only ``j0``, ``identity`` and
    ``stopped`` (``STOP_GRANTS``) and withholds every other grant (``stop_scope_only``); every writer, the use and
    submission checks, closure, post-closure records, the summary and the second fit's admission refuse it. No caller
    flag, copy or mapping turns it into a full context; re-entering the full path needs :func:`fit_context` with all of
    its live checks."""
    return _context(run_id=run_id, fit=fit, t0_utc=t0_utc, weights_length=weights_length, cloud_raw=cloud_raw,
                    terms_raw=terms_raw, terms_sha256=terms_sha256, go_ahead_raw=go_ahead_raw,
                    ledger_row_raw=ledger_row_raw, source_raw=source_raw, rate_raw=rate_raw, inputs=inputs,
                    admission=None, admission_raw=admission_raw, window_raw=window_raw, live=False)


def _context(*, run_id: str, fit: str, t0_utc: str, weights_length: int, cloud_raw: bytes, terms_raw: bytes,
             terms_sha256: str, go_ahead_raw: bytes, ledger_row_raw: bytes, source_raw: bytes, rate_raw: bytes,
             inputs: CheckedInputs, admission: LimitedAdmission | None, admission_raw: bytes | None,
             window_raw: bytes | None, live: bool) -> FitContext:
    check_run_fit(run_id, fit)
    refuse_unless(live or type(admission_raw) is bytes, "admission_unbound",
                  "a stop-only recovery rebuilds only a limited_b fit from its durable admission record")
    t0 = utc_seconds(t0_utc, "t0")
    refuse_unless(type(inputs) is CheckedInputs, "authority_unavailable", "the checked inputs are not a boundary")
    for raw in (go_ahead_raw, ledger_row_raw, source_raw, rate_raw):
        refuse_unless(type(raw) is bytes and 0 < len(raw) <= RECORD_MAX, "evidence_invalid",
                      "every evidence is bounded, non-empty bytes")
    terms = read_terms(terms_raw, terms_sha256, purpose=REHEARSAL_PURPOSE)
    refuse_unless(utc_seconds(terms.recorded_utc, "terms recorded") <= t0, "terms_time_invalid",
                  "the terms were recorded after t0")
    configured = pinned_configured_rate(cloud_raw)
    wave_id, app_name = _go_ahead_wave(inputs, go_ahead_raw, run_id, fit)
    entry = _boundary(inputs, "rate", RateEntry, rate_raw)
    rate = envelope_rate(entry, configured, launch_date=t0_utc[:10])
    envelope = fit_envelope(fit, terms, rate, weights_length=weights_length)
    row = _boundary(inputs, "ledger_row", LedgerRow, ledger_row_raw)
    refuse_unless(_strings(row.run_id, row.wave_id, row.app_name, row.projected_usd, row.recorded_utc)
                  and (row.run_id, row.wave_id, row.app_name) == (run_id, wave_id, app_name), "ledger_row_unbound",
                  "the L1 row is not this run's wave and App")
    refuse_unless(utc_seconds(row.recorded_utc, "L1 recorded") <= t0, "j0_time_unproved",
                  "the L1 row was recorded after t0")
    stored_reservation_covers(row.projected_usd, envelope.total_usd)
    commit = _boundary(inputs, "accepted_source", str, source_raw)
    refuse_unless(_COMMIT.fullmatch(commit) is not None, "source_invalid", "the accepted source is not a Git object ID")
    evidence = {"terms_sha256": terms.sha256, "cloud_config_sha256": sha256_hex(cloud_raw),
                "go_ahead_sha256": sha256_hex(go_ahead_raw), "ledger_row_sha256": sha256_hex(ledger_row_raw),
                "rate_entry_sha256": sha256_hex(rate_raw), "accepted_source_sha256": sha256_hex(source_raw)}
    admitted = None
    if admission is None and admission_raw is None:
        refuse_unless(window_raw is None, "admission_unchecked", "a window binds only a checked limited admission")
    else:
        refuse_unless(type(admission_raw) is bytes and 0 < len(admission_raw) <= ADMISSION_MAX, "admission_unbound",
                      "the durable pre-L1 admission record is not bounded, non-empty bytes")
        if admission is not None:
            refuse_unless(type(admission) is LimitedAdmission and admission.checked is _CHECKED
                          and (admission.run_id, admission.fit) == (run_id, fit), "admission_unchecked",
                          "the limited admission was not built by the preflight for this fit")
            refuse_unless(admission_raw == admission.record, "admission_unbound",
                          "the durable pre-L1 record is not the record the preflight checked")
        # R6-S7: in process as in a recovery between L1 and J0 (C-4), the reservation must pin exactly this record. A
        # stop-only recovery (G-1) reads no live pin: the placed, captured J0 /3 binds the record's SHA-256 instead.
        if live:
            pin = _boundary(inputs, "admission_pin", str, ledger_row_raw)
            refuse_unless(sha256_hex(admission_raw) == pin, "admission_unbound",
                          "the pre-L1 record is not the one the reservation pins")
        record = parse_strict(admission_raw, limit=ADMISSION_MAX, canonical=True)
        refuse_unless(type(record) is dict and set(record) == ADMISSION_FIELDS and record["schema"] == ADMISSION_SCHEMA
                      and (record["run_id"], record["fit"]) == (run_id, fit) and type(record["limited"]) is dict
                      and type(record["evidence"]) is dict, "admission_unbound", "not this fit's pre-L1 record")
        refuse_unless(type(window_raw) is bytes and 0 < len(window_raw) <= RECORD_MAX, "evidence_invalid",
                      "the window is bounded, non-empty bytes")
        l1, horizon = utc_seconds(row.recorded_utc, "L1 recorded"), envelope.lifecycle.horizon_s
        window = _boundary(inputs, "window", PiWindow, window_raw)
        for moment in (l1, t0):                                    # C-5: the planned submission too
            window_check(window, run_id=run_id, fit=fit, at_s=moment, horizon_s=horizon)
        evidence["window_sha256"] = sha256_hex(window_raw)
        block = record["limited"]
        try:
            cash_at = utc_seconds(block["cash_limit"]["attested_utc"], "attested")
            same = ({key: value for key, value in evidence.items() if key != "ledger_row_sha256"} == record["evidence"]
                    and record["envelope_total_usd"] == format(envelope.total_usd, "f")
                    and utc_seconds(record["checked_utc"], "preflight") <= l1 and cash_at <= l1
                    and l1 - cash_at <= FRESHNESS_S and block["acceptance"] == ACCEPTANCE
                    and block["acceptance_authority"] == acceptance_authority()
                    and block["operator"] == operator_binding()
                    and block["window"]["sha256"] == evidence["window_sha256"])
        except (KeyError, TypeError):
            same = False
        refuse_unless(same, "admission_unbound", "J0 /3 binds only the inputs the preflight validated before L1")
        try:
            admitted_allocation = (block["allocation"]["allocation_id"], block["allocation"]["m5_sha256"])
        except (KeyError, TypeError):
            admitted_allocation = None
        refuse_unless(admitted_allocation is not None and _strings(*admitted_allocation), "allocation_unbound",
                      "the admission record names no allocation and M-5 pin")
        if live:                                                    # R6-S7: the one allocation, re-read at use
            allocation = _boundary(inputs, "allocation", Allocation)
            refuse_unless((allocation.allocation_id, allocation.m5_sha256, allocation.run_id, allocation.fits)
                          == (*admitted_allocation, run_id, FITS), "allocation_unbound",
                          "the admitted allocation is not the one allocation of this run")
        evidence["admission_sha256"] = sha256_hex(admission_raw)
        admitted = admission_raw
    context = FitContext(run_id, fit, wave_id, app_name, t0_utc, terms, envelope, weights_length,
                         MappingProxyType(evidence), commit, row.recorded_utc, admitted)
    object.__setattr__(context, "checked", _CHECKED if live else _STOP_ONLY)   # the builder's marker, never copied
    return context


@dataclass(frozen=True)
class LimitedAdmission:
    """What :func:`limited_preflight` validated before L1 (R6-4, C-4): the exact pre-L1 admission record to persist
    durably before the reservation, and its SHA-256. Build it only with that function."""
    run_id: str
    fit: str
    checked_utc: str                      # the trusted clock at the preflight, no later than L1
    record: bytes                         # canonical ``cxr_audit.rehearsal_limited_admission/1``
    sha256: str
    checked: object = field(default=None, init=False, repr=False, compare=False)


def limited_preflight(*, run_id: str, fit: str, weights_length: int, cloud_raw: bytes, terms_raw: bytes,
                      terms_sha256: str, go_ahead_raw: bytes, source_raw: bytes, rate_raw: bytes, window_raw: bytes,
                      inputs: CheckedInputs, prior: Authority | None = None,
                      purpose: str = REHEARSAL_PURPOSE) -> LimitedAdmission:
    """Before L1, for limited_b only (R6-2 to R6-4): the M-4 synthetic rehearsal terms, the go-ahead, the accepted
    source, the fresh rate and envelope, the PI-confirmed window covering now + H, the pinned acceptance and operator
    authority, the one allocation (US$5 for its ordered fits), and the project guard on the complete effective
    accounting view, which must not yet represent this fit: it is the pre-reservation basis the admission records
    (R6-S7). The second fit also needs the first fit's checked :class:`Authority`, current under :func:`_current_prior`
    (this run, allocation and M-5 pin, exactly the first fit's complete current reads, and the same state derived now
    through the ``prior_state`` boundary; R6-S3, R6-S4, R62-1): closed
    limited, every read recorded, no contradiction, and exactly one fresh read bound to the credit entry this guard
    consumes, taken after the first fit's closure and before now. That read's own age is bounded only by that order;
    the freshness of the money available comes from the credit entry's cash-limit attestation, never from the read
    (N-a). No J0 digest is needed: J0 /3 binds these inputs after L1."""
    check_run_fit(run_id, fit)
    refuse_unless(purpose == REHEARSAL_PURPOSE, "acceptance_not_for_study_waves",
                  "limited_b is for the two-fit synthetic rehearsal only")
    refuse_unless(type(inputs) is CheckedInputs, "authority_unavailable", "the checked inputs are not a boundary")
    for raw in (go_ahead_raw, source_raw, rate_raw, window_raw):
        refuse_unless(type(raw) is bytes and 0 < len(raw) <= RECORD_MAX, "evidence_invalid",
                      "every evidence is bounded, non-empty bytes")
    terms = read_terms(terms_raw, terms_sha256, purpose=REHEARSAL_PURPOSE)
    refuse_unless(terms.basis == BASIS_M4, "acceptance_not_for_study_waves",
                  "limited_b rests on the PI M-4 assumed basis of the synthetic rehearsal only")
    configured = pinned_configured_rate(cloud_raw)
    _go_ahead_wave(inputs, go_ahead_raw, run_id, fit)
    commit = _boundary(inputs, "accepted_source", str, source_raw)
    refuse_unless(_COMMIT.fullmatch(commit) is not None, "source_invalid", "the accepted source is not a Git object ID")
    now = _boundary(inputs, "clock", int)
    refuse_unless(now >= 0, "boundary_invalid", "the trusted clock is not a time")
    rate = envelope_rate(_boundary(inputs, "rate", RateEntry, rate_raw), configured, launch_date=_utc(now)[:10])
    envelope = fit_envelope(fit, terms, rate, weights_length=weights_length)
    window = window_check(_boundary(inputs, "window", PiWindow, window_raw), run_id=run_id, fit=fit, at_s=now,
                          horizon_s=envelope.lifecycle.horizon_s)
    allocation = _boundary(inputs, "allocation", Allocation)
    tail = _boundary(inputs, "accounting", AccountingTail)
    cash = cash_attestation(tail, at_s=now)
    basis = tail_record(tail)
    refuse_unless(fit not in basis["represented_usd"], "reservation_exists",
                  "the accounting view already represents this fit: the guard needs its pre-reservation view")
    liabilities, prior_state = {}, None
    if fit == FITS[0]:
        refuse_unless(prior is None, "prior_fit_unbound", "the first fit has no prior fit")
    else:
        state = _current_prior(prior, inputs, run_id=run_id, allocation=allocation)
        credit = [read for read in state["reads"] if read["purpose"] == PRE_FIT2_CREDIT]
        refuse_unless(len(credit) == 1 and credit[0]["credit_entry"] == dict(tail.credit_entry), "credit_entry_unbound",
                      "the first fit's fresh read does not name the credit entry this guard consumes")
        read_s = utc_seconds(credit[0]["read_utc"], "read")
        refuse_unless(utc_seconds(state["j12l_utc"], "closure") <= read_s <= now, "cost_timing",
                      "the fresh read is not after the first fit's closure and before this L1")
        liabilities, prior_state = {FITS[0]: Decimal(state["liability_usd"])}, prior_binding(state)
    bound = allocation_check(allocation, run_id=run_id, fit=fit, liabilities=liabilities, new_usd=envelope.total_usd)
    refuse_unless(sha256_hex(cloud_raw) == CLOUD_CONFIG_SHA256, "cloud_config_unbound", "the configuration is not pinned")
    import yaml  # PyYAML, as in rehearsal_terms.pinned_configured_rate; the bytes are the pinned snapshot

    headroom = guard(effective_view(tail, liabilities), guard_policy(yaml.safe_load(cloud_raw.decode("utf-8"))),
                     new_usd=envelope.total_usd)
    evidence = {"terms_sha256": terms.sha256, "cloud_config_sha256": sha256_hex(cloud_raw),
                "go_ahead_sha256": sha256_hex(go_ahead_raw), "rate_entry_sha256": sha256_hex(rate_raw),
                "accepted_source_sha256": sha256_hex(source_raw), "window_sha256": sha256_hex(window_raw)}
    limited = {"acceptance": ACCEPTANCE, "acceptance_authority": acceptance_authority(),
               "operator": operator_binding(), "window": {"sha256": evidence["window_sha256"], **window},
               "allocation": {"allocation_id": bound["allocation_id"], "m5_sha256": bound["m5_sha256"]},
               "credit_entry": dict(tail.credit_entry), "cash_limit": cash, "prior": prior_state,
               "preflight_utc": _utc(now)}
    record = canonical_bytes({"schema": ADMISSION_SCHEMA, "run_id": run_id, "fit": fit, "checked_utc": _utc(now),
                              "evidence": evidence, "envelope_total_usd": format(envelope.total_usd, "f"),
                              "limited": limited, "guard": {**headroom, "basis": basis}}, newline=True)
    refuse_unless(len(record) <= ADMISSION_MAX, "admission_unbound", "the pre-L1 record exceeds its bound")
    admission = LimitedAdmission(run_id, fit, _utc(now), record, sha256_hex(record))
    object.__setattr__(admission, "checked", _CHECKED)
    return admission


def _current_reads(inputs: CheckedInputs, run_id: str, fit: str, app_id: Any) -> list[str]:
    """The SHA-256 of every currently accepted read of ``fit``, in order, from the ``pi_reads`` and ``read_pins``
    boundaries: the complete set, never a caller's selection."""
    raws = _boundary(inputs, "pi_reads", tuple, run_id, fit)
    pins = _boundary(inputs, "read_pins", tuple, run_id, fit)
    return [read.sha256 for read in read_pi_reads(raws, pins, run_id=run_id, fit=fit, app_id=app_id)]


PRIOR_IDENTITY = ("fit", "run_id", "allocation_id", "m5_sha256", "j0_sha256", "admission_sha256", "app_id")


def _prior_holds(state: Mapping[str, Any]) -> None:
    """The first fit's state holds the second fit unless its capture log is intact, every read is recorded and PASSes
    with a bounded liability, and it is closed limited."""
    refuse_unless(state["capture_fault"] is None, "capture_tail_held",
                  "the first fit's capture log has a damaged or incomplete tail: advancement holds")
    refuse_unless(state["contradiction"] is None, "prior_fit_contradicted",
                  "a read of the first fit confirms a monetary breach: advancement holds")
    refuse_unless(not state["indeterminate"] and state["liability_usd"] is not None, "cost_indeterminate",
                  "a read of the first fit cannot show it is within every bound: held")
    refuse_unless(state["closed"] is True and state["post_closure_valid"] is True and state["pending"] == 0,
                  "prior_fit_held", "the first fit is not closed limited with every read recorded")


def _prior_now(inputs: CheckedInputs, *, run_id: str, admitted: Mapping[str, Any]) -> dict:
    """R62-1: the first fit's state now, derived afresh through the trusted ``prior_state`` boundary (unavailable by
    default), never a saved authority. It must be the checked limited authority of this run's first fit with exactly the
    admitting identity ``admitted`` (fit, run, allocation, M-5 pin, J0, admission record and App;
    ``prior_state_unbound``), and its current closure, post-closure records, reads and capture log must not hold."""
    current = _boundary(inputs, "prior_state", Authority, run_id, FITS[0])
    refuse_unless(current.checked is _CHECKED and (current.run_id, current.fit) == (run_id, FITS[0])
                  and current.limited_raw is not None, "prior_state_unbound",
                  "the current-state boundary did not return the first fit's checked limited authority")
    state = current.limited
    refuse_unless(all(state[key] == admitted[key] for key in PRIOR_IDENTITY), "prior_state_unbound",
                  "the first fit's current state names another fit, run, allocation, M-5 pin, J0, admission or App")
    _prior_holds(state)
    return state


def _current_prior(prior: Any, inputs: CheckedInputs, *, run_id: str, allocation: Allocation) -> dict:
    """The first fit's state at the second fit's advancement (R6-S3, R6-S4, R62-1). A checked :class:`Authority` proves
    only how it was built, not that it is current: its state must name this run, allocation and M-5 pin, the first
    fit's complete accepted read set, re-read now through the boundaries, must be exactly the reads it was derived from,
    and the state derived now through the ``prior_state`` boundary must equal it, closure, post-closure records and
    capture log included (``prior_fit_stale``: derive it afresh). Only then are its closure, records, checks and
    liability used."""
    refuse_unless(type(prior) is Authority and prior.checked is _CHECKED and (prior.run_id, prior.fit)
                  == (run_id, FITS[0]) and prior.limited_raw is not None, "prior_fit_unbound",
                  "the second fit needs the first fit's checked limited authority")
    state = prior.limited
    refuse_unless((state["run_id"], state["allocation_id"], state["m5_sha256"])
                  == (run_id, allocation.allocation_id, allocation.m5_sha256), "allocation_unbound",
                  "the first fit was admitted under another run, allocation or M-5 pin")
    refuse_unless(_current_reads(inputs, run_id, FITS[0], state["app_id"])
                  == [read["sha256"] for read in state["reads"]], "prior_fit_stale",
                  "the first fit's accepted reads are not the ones its state was derived from")
    _prior_holds(state)
    current = _prior_now(inputs, run_id=run_id, admitted=state)
    refuse_unless(current == state, "prior_fit_stale",
                  "the first fit's current closure, post-closure records or capture log are not the saved state")
    return current


def _use_check(context: FitContext, inputs: CheckedInputs, ledger_row_raw: bytes) -> tuple[int, AccountingTail]:
    """:func:`limited_use_check`, also returning the accounting view it checked."""
    refuse_unless(type(context) is FitContext and context.checked is _CHECKED and context.admission_raw is not None,
                  "context_unchecked", "only a checked limited_b context is used under its admission")
    refuse_unless(type(inputs) is CheckedInputs and type(ledger_row_raw) is bytes
                  and sha256_hex(ledger_row_raw) == context.evidence["ledger_row_sha256"], "admission_unbound",
                  "the L1 row is not the one J0 /3 binds")
    refuse_unless(_boundary(inputs, "admission_pin", str, ledger_row_raw) == context.evidence["admission_sha256"],
                  "admission_unbound", "the reservation does not pin this checked admission")
    record = context.admission_record()
    block = record["limited"]
    allocation = _boundary(inputs, "allocation", Allocation)
    refuse_unless((allocation.allocation_id, allocation.m5_sha256, allocation.run_id, allocation.fits) == (
        block["allocation"]["allocation_id"], block["allocation"]["m5_sha256"], context.run_id, FITS),
        "allocation_unbound", "the admitted allocation is not the one allocation of this run")
    now = _boundary(inputs, "clock", int)
    tail = _boundary(inputs, "accounting", AccountingTail)
    cash_attestation(tail, at_s=now)
    refuse_unless(dict(tail.credit_entry) == block["credit_entry"], "credit_entry_unbound",
                  "the accounting view no longer names the credit entry the admission consumed")
    row = _boundary(inputs, "ledger_row", LedgerRow, ledger_row_raw)
    reserved_view_check(tail, record["guard"]["basis"], fit=context.fit, projected_usd=row.projected_usd)
    prior = block["prior"]
    if prior is not None:
        refuse_unless(_current_reads(inputs, context.run_id, FITS[0], prior["app_id"]) == prior["reads"],
                      "prior_fit_stale", "the first fit's accepted reads are not the ones this fit was admitted on")
        state = _prior_now(inputs, run_id=context.run_id, admitted={**prior, "run_id": context.run_id,
                                                                    **block["allocation"]})
        refuse_unless(prior_binding(state) == prior, "prior_fit_stale",
                      "the first fit's current closure or reads are not those this fit was admitted on")
    return now, tail


def limited_use_check(context: FitContext, inputs: CheckedInputs, ledger_row_raw: bytes) -> int:
    """R6-S7, at use: before J0 /3 is placed and again immediately before submission, the values that may change after
    L1 are re-read through their independently bound boundaries and compared with the checked admission:

    * the reservation (the ``admission_pin`` of this exact L1 row) still pins exactly this admission record;
    * the allocation boundary still returns the admitted allocation, M-5 pin, run and ordered fits;
    * the accounting view names the admitted credit entry, its US$0 cash-limit attestation is fresh now, and the view
      is the admitted pre-reservation basis plus exactly this fit's reservation, never counted twice
      (``guard_basis_changed``);
    * for the second fit, the first fit's complete current accepted reads are exactly those it was admitted on, and its
      state derived now through the ``prior_state`` boundary has the admitting identity, does not hold and binds the
      same J12L, reads and liability (R62-1).

    Any difference refuses, and the reservation stays as it is. Returns the trusted time read at the start of the check;
    the reads after it may delay, so a submission anchors its own final time (:func:`limited_submission_check`). It is
    a generated predicate only: the physical reservation writer that decides the guard atomically with the durable L1
    acknowledgement and pins the admitting record, and any storage, is unavailable here."""
    return _use_check(context, inputs, ledger_row_raw)[0]


def limited_submission_check(context: FitContext, inputs: CheckedInputs, window_raw: bytes,
                             ledger_row_raw: bytes) -> int:
    """C-5 and R62-2, immediately before submission, for the same window J0 /3 binds: the window at a first trusted
    time, then :func:`limited_use_check` and the fit's capture log with no damaged or incomplete tail (R6-S5). Those
    reads may delay, so one final trusted time t is anchored after them, never earlier than the times already checked:
    start <= t, t + H <= the window's end and the cash-limit attestation the use check accepted is still fresh at t.
    Returns that same t. A delayed submission refuses (``window_too_short``, ``cash_limit_unattested``) and the
    reservation stays held. It is a predicate only: no submission route exists here, and the future operational client
    must still bind its actual immediate submission to the returned t, which is unavailable and not claimed."""
    refuse_unless(type(context) is FitContext and context.checked is _CHECKED and context.admission_raw is not None,
                  "context_unchecked", "only a checked limited_b context is submitted under a window")
    refuse_unless(type(inputs) is CheckedInputs and type(window_raw) is bytes
                  and sha256_hex(window_raw) == context.evidence["window_sha256"], "admission_unbound",
                  "the window is not the one J0 /3 binds")
    window, horizon = _boundary(inputs, "window", PiWindow, window_raw), context.lifecycle.horizon_s
    first = _boundary(inputs, "clock", int)
    window_check(window, run_id=context.run_id, fit=context.fit, at_s=first, horizon_s=horizon)
    used, tail = _use_check(context, inputs, ledger_row_raw)
    refuse_unless(_capture_chain(inputs, context).fault is None, "capture_tail_held",
                  "the fit's capture log has a damaged or incomplete tail: nothing is submitted")
    final = _boundary(inputs, "clock", int)
    refuse_unless(first <= used <= final, "boundary_invalid", "the trusted clock went back during the check")
    window_check(window, run_id=context.run_id, fit=context.fit, at_s=final, horizon_s=horizon)
    cash_attestation(tail, at_s=final)
    return final


def _capture_chain(inputs: CheckedInputs, context: FitContext) -> CaptureChain:
    """The fit's chained capture log through the trusted boundary only; a boundary that raises is a sticky fault."""
    function = inputs.capture_log
    refuse_unless(function is not None, "authority_unavailable", "no trusted capture log boundary is available")
    try:
        chunks = function()
    except Exception:  # noqa: BLE001 - a boundary that raises grants nothing; its text is never echoed
        return CaptureChain(MappingProxyType({}), "boundary_failed")
    return read_capture_chain(chunks, run_id=context.run_id, fit=context.fit,
                              j0_sha256=sha256_hex(context.j0_bytes()), j0_name=FILES["J0"])


# ---- the authority ----

@dataclass(frozen=True)
class Grant:
    granted: bool
    reason: str | None
    evidence: tuple[str, ...] = ()        # the journal entries it rests on; their digests are in the snapshot


@dataclass(frozen=True)
class StopDisposition:
    """The stop branch this authority's own snapshot accepts, exactly as ``_stopped`` validates a round: after the
    granted outcome with J6's digest, otherwise the bounded safety stop. It is evidence for a stop intent only and
    grants nothing (inc2b R2B-3); a stop-only authority derives it without exporting the outcome grant."""
    branch: str                           # one of STOP_BRANCHES
    identity_sha256: str                  # the proved identity record's digest
    outcome_sha256: str | None            # J6's digest after the outcome, None for the safety stop


@dataclass(frozen=True)
class Authority:
    run_id: str
    fit: str
    snapshot: Mapping[str, str]           # every entry -> SHA-256, file identity, "directory" or "partial"
    state: JournalState
    grants: Mapping[str, Grant]
    app_id: str | None
    identity_source: str | None           # "J2" or "lookup"
    validation: Mapping[str, Any] | None  # the frame validation re-derived from J3's saved bytes (N-4)
    outcome: str | None
    terms: Mapping[str, Any]              # Terms.basis_record(): every result says ASSUMED_UNDER_M4 or BLOCKED (R-b)
    assumption_report: Mapping[str, Any] | None    # D-4, from the validated J9 and J11 only; None unless M-4
    # The limited state (R6-2, R6-S4) as canonical bytes (R6-S2): identity, reads, liability, contradiction. None for a
    # strict fit or when the read set is unavailable (holds).
    limited_raw: bytes | None = None
    capture_fault: str | None = None               # R6-S5: the sticky fault after the capture log's validated prefix
    # inc2b R2B-3: the branch a stop round must bind under this snapshot; None without a proved identity or when the
    # journal changed while it was authorized.
    stop_disposition: StopDisposition | None = None
    checked: object = field(default=None, init=False, repr=False, compare=False)

    def granted(self, name: str) -> bool:
        return self.grants[name].granted

    @property
    def limited(self) -> dict | None:
        """A detached copy of the limited state, parsed afresh; mutating it never changes this authority (R6-S2)."""
        return None if self.limited_raw is None else json.loads(self.limited_raw)


def _snapshot(journal: Path, state: JournalState) -> tuple[dict[str, str], dict[str, bytes]]:
    digests, raws = {}, {}
    for name in state.files:
        if name.endswith("/"):
            digests[name] = "directory"
        elif name.split("/")[0] in (RECEIVED, REFUSED, OUTPUTS):
            try:
                info = os.lstat(journal / name)
                digests[name] = f"file:{info.st_dev}:{info.st_ino}:{info.st_size}:{info.st_nlink}:{info.st_mtime_ns}"
            except OSError:
                digests[name] = "unreadable"
        else:
            try:
                final = read_final(journal / name)
            except RehearsalRefusal as exc:
                digests[name] = f"unreadable:{exc.reason}"
                continue
            digests[name] = sha256_hex(final.raw)
            if final.links == 1:
                raws[name] = final.raw
    for name in state.partials:
        digests[name] = "partial"
    return digests, raws


def _check_paths(paths: Any, context: FitContext) -> None:
    refuse_unless(type(paths) is FitPaths and paths.journal == paths.fit_dir / "journal"
                  and paths.fit_dir.name == context.fit and paths.fit_dir.parent.name == context.run_id
                  and paths.locks == paths.fit_dir.parent / "locks" / context.fit, "paths_invalid",
                  "the paths are not this run's and fit's layout")


def authorize(paths: FitPaths, *, context: FitContext, inputs: CheckedInputs, readers: ProviderReaders) -> Authority:
    """Every authority of the fit's journal, each granted from validated content or withheld with its reason."""
    return _authorize(paths, context, inputs, readers)[0]


def _authorize(paths: FitPaths, context: FitContext, inputs: CheckedInputs,
               readers: ProviderReaders) -> tuple[Authority, _Authorizer]:
    stop_only = type(context) is FitContext and context.checked is _STOP_ONLY
    refuse_unless(type(context) is FitContext and (context.checked is _CHECKED or stop_only), "context_unchecked",
                  "the context was not built from checked evidence")
    refuse_unless(type(inputs) is CheckedInputs and type(readers) is ProviderReaders, "authority_unavailable",
                  "the boundaries are not the typed boundaries")
    _check_paths(paths, context)
    refuse_unless(paths.journal.is_dir(), "journal_absent", "the fit has no journal")
    f_cap = context.lifecycle.f_cap                                 # F-H: both scans keep frames within it only
    state = scan(paths.journal, run_id=context.run_id, fit=context.fit, f_cap=f_cap)
    digests, raws = _snapshot(paths.journal, state)
    work = _Authorizer(paths.journal, context, inputs, readers, state, raws)
    work.stop_only = stop_only
    # G-1: a stop-only context derives J0, the identity and the stop (an after-outcome stop validates its outcome
    # internally as a proof dependency) and exports nothing else.
    grants = {name: work.grant(name) if not stop_only or name in STOP_GRANTS else Grant(False, "stop_scope_only")
              for name in (*GRANTS, *LIMITED_GRANTS)}
    limited = None if stop_only else work.limited_summary()
    disposition = work.stop_disposition()
    again = scan(paths.journal, run_id=context.run_id, fit=context.fit, f_cap=f_cap)
    if _snapshot(paths.journal, again)[0] != digests or again.files != state.files:
        grants, limited = {name: Grant(False, "snapshot_changed") for name in (*GRANTS, *LIMITED_GRANTS)}, None
        disposition = None
        work.invalidate(grants)                                     # R6-S1: authoritative for every writer too
    shown = (None, None, None) if stop_only else (work.validation, work.outcome, work.assumption_report)
    result = Authority(context.run_id, context.fit, MappingProxyType(digests), state, MappingProxyType(grants),
                       work.app_id, work.identity_source, shown[0], shown[1],
                       MappingProxyType(context.terms.basis_record()), shown[2],
                       None if limited is None else canonical_bytes(limited, newline=False), work.capture_fault,
                       disposition)
    object.__setattr__(result, "checked", _STOP_ONLY if stop_only else _CHECKED)
    return result, work


class _Authorizer:
    def __init__(self, journal: Path, context: FitContext, inputs: CheckedInputs, readers: ProviderReaders,
                 state: JournalState, raws: Mapping[str, bytes]):
        self.journal, self.ctx, self.inputs, self.readers, self.state, self.raws = (
            journal, context, inputs, readers, state, raws)
        self.memo: dict[str, Grant] = {}
        self.captures: dict[str, Capture] = {}
        self.chained: list[str] | None = None
        self.app_id = self.identity_name = self.identity_source = None
        self.validation: dict | None = None
        self.facts: tuple[dict, dict | None] | None = None
        self.outcome: str | None = None
        self.inventory: dict | None = None
        self.cost_core: dict | None = None
        self.assumption_report: dict | None = None
        self.receipts: Mapping | None = None
        self.capture_fault: str | None = None
        self.reads: tuple[PiRead, ...] | None = None
        self.closure_utc: str | None = None
        self.invalidated = False
        self.stop_only = False

    # -- plumbing --

    def invalidate(self, grants: Mapping[str, Grant]) -> None:
        """R6-S1: the journal changed between the two snapshots. Every cached grant becomes the returned refusal and
        every later use of this worker refuses, so no writer can rest on the first snapshot."""
        self.memo, self.invalidated = dict(grants), True

    def current(self) -> None:
        refuse_unless(not self.invalidated, "snapshot_changed", "the journal changed while it was authorized")

    def advancing(self) -> None:
        """G-1: the limited reads, closure and post-closure records are advancement; a stop-only worker refuses them."""
        self.current()
        refuse_unless(not self.stop_only, "stop_scope_only", "a stop-only recovery context authorizes no advancement")

    def grant(self, name: str) -> Grant:
        if name not in self.memo:
            try:
                self.memo[name] = Grant(True, None, tuple(getattr(self, f"_{name}")()))
            except RehearsalRefusal as exc:
                self.memo[name] = Grant(False, exc.reason)
        return self.memo[name]

    def stop_disposition(self) -> StopDisposition | None:
        """inc2b R2B-3: the branch ``_stopped`` accepts under this snapshot, from the same validated outcome grant (a
        proof dependency, computed under a stop-only context too); None unless the identity is proved."""
        if not self.grant("identity").granted:
            return None
        identity = self.sha(self.identity_name)
        if self.grant("outcome").granted:
            return StopDisposition(STOP_BRANCHES[0], identity, self.sha(FILES["J6"]))
        return StopDisposition(STOP_BRANCHES[1], identity, None)

    def need(self, name: str) -> None:
        self.current()
        grant = self.grant(name)
        refuse_unless(grant.granted, f"{name}_withheld", f"{name} is withheld")

    def placed(self, key: str) -> bool:
        return key in self.state.events and FILES[key] not in self.state.survivors

    def raw(self, name: str) -> bytes:
        raw = self.raws.get(name)
        refuse_unless(raw is not None, "record_unreadable", "a needed record is not one readable final file")
        return raw

    def sha(self, name: str) -> str:
        return sha256_hex(self.raw(name))

    def ref(self, name: str) -> dict:
        return {"name": name, "sha256": self.sha(name)}

    def record(self, name: str, key: str) -> dict:
        doc = parse_strict(self.raw(name), limit=RECORD_MAX, canonical=True)
        refuse_unless(type(doc) is dict and set(doc) == FIELDS[key] | {"schema", "run_id", "fit"}
                      and doc["schema"] == RECORD_SCHEMAS[key] and doc["run_id"] == self.ctx.run_id
                      and doc["fit"] == self.ctx.fit, "record_invalid", "a record is not this fit's exact record")
        return doc

    def checked(self, key: str, checker) -> dict:
        doc = parse_strict(self.raw(FILES[key]), limit=RECORD_MAX, canonical=True)
        return checker(doc, run_id=self.ctx.run_id, fit=self.ctx.fit)

    def capture_chain(self) -> Mapping:
        """The fit's chained log, read once per authorization through the trusted ``capture_log`` boundary only. Its
        validated prefix and its sticky fault are kept (R6-S5)."""
        if self.receipts is None:
            chain = _capture_chain(self.inputs, self.ctx)
            self.receipts, self.capture_fault = chain.receipts, chain.fault
        return self.receipts

    def intact_log(self) -> None:
        """R6-S5: closure, post-closure records and every advancement need the whole log validated. A fault after the
        prefix holds them, sticky; it is never skipped, repaired or retried."""
        self.capture_chain()
        refuse_unless(self.capture_fault is None, "capture_tail_held",
                      "the capture log has a damaged or incomplete tail: closure and advancement hold")

    def chained_capture(self, name: str, raw: bytes) -> Capture:
        """A limited fit's capture (R6-5, R6-S5): the receipt for ``name`` in the validated prefix of the fit's chained
        log, binding the exact bytes and size and dated no later than the trusted clock. An entry whose receipt is not
        in the prefix is unproved; when the log has a fault, nothing after it is invented (``capture_tail_held``)."""
        receipt = self.capture_chain().get(name)
        refuse_unless(receipt is not None or self.capture_fault is None, "capture_tail_held",
                      "the entry's receipt is not in the capture log's validated prefix before its fault")
        refuse_unless(receipt is not None and receipt.sha256 == sha256_hex(raw) and receipt.bytes == len(raw),
                      "capture_unbound", "the chain holds no receipt for this entry's exact bytes")
        refuse_unless(receipt.utc_s <= self.now(), "capture_unbound", "a receipt is dated after the trusted clock")
        return Capture(receipt.utc_s, receipt.seq, name, receipt.sha256)

    def capture(self, name: str) -> Capture:
        if name not in self.captures:
            raw = self.raw(name)
            if self.ctx.admission_raw is not None:
                self.captures[name] = self.chained_capture(name, raw)
                return self.captures[name]
            capture = _boundary(self.inputs, "capture", Capture, name, raw)
            refuse_unless(type(capture.utc_s) is int and capture.utc_s >= 0 and type(capture.sequence) is int
                          and capture.sequence >= 0, "boundary_invalid", "a capture is not a time and an order")
            refuse_unless(capture.name == name and capture.sha256 == sha256_hex(raw), "capture_unbound",
                          "the capture receipt names another entry or other bytes")
            self.captures[name] = capture
        return self.captures[name]

    def follows(self, later: str, earlier: str) -> bool:
        """Whether ``later`` was captured after ``earlier``, in order and in time."""
        a, b = self.capture(later), self.capture(earlier)
        return a.sequence > b.sequence and a.utc_s >= b.utc_s

    def now(self) -> int:
        now = _boundary(self.inputs, "clock", int)
        refuse_unless(now >= 0, "boundary_invalid", "the trusted clock is not a time")
        return now

    # -- J0, J1 and the App identity --

    def _j0(self) -> list[str]:
        refuse_unless(self.placed("J0"), "j0_absent", "no J0 is placed")
        name = FILES["J0"]
        refuse_unless(self.raw(name) == self.ctx.j0_bytes(), "j0_unvalidated",
                      "J0 is not the intent the checked context derives")
        refuse_unless(self.capture(name).utc_s >= self.ctx.t0_s, "j0_time_unproved", "J0 was captured before its t0")
        return [name]

    def process_record(self) -> list[str]:
        """J1 on the live path only. It is optional; the scan places only a valid one bound to J0 (1729 line 34), so an
        invalid J1 is a retained gap that withholds publication. It is never part of the identity (F-B)."""
        if not self.placed("J1"):
            return []
        doc = self.checked("J1", check_j1)
        refuse_unless(doc["j0_sha256"] == self.sha(FILES["J0"]), "j1_invalid", "J1 is not this J0's process record")
        return [FILES["J1"]]

    def _identity(self) -> list[str]:
        self.need("j0")
        j0 = self.sha(FILES["J0"])
        if self.placed("J2"):
            name = FILES["J2"]
            doc = self.record(name, "J2")
            refuse_unless(doc["j0_sha256"] == j0 and doc["app_name"] == self.ctx.app_name
                          and _provider_id(doc["app_id"]), "j2_invalid", "J2 is not this J0's App")
            self.app_id, self.identity_name, self.identity_source = doc["app_id"], name, "J2"
            return [FILES["J0"], name]
        kind = self.state.app_lookup
        refuse_unless(kind is not None, "identity_absent", "neither J2 nor an App lookup is placed")
        name = APP_LOOKUP[kind]
        doc = self.record(name, "LOOKUP")
        reads = [numbered_name("APPR", n) for n in self.state.numbered["APPR"]]
        refuse_unless(doc["j0_sha256"] == j0 and doc["kind"] == kind and doc["reads"] == [self.ref(r) for r in reads]
                      and (_provider_id(doc["app_id"]) if kind == "recovered" else doc["app_id"] is None),
                      "lookup_invalid", "the lookup does not bind J0 and every App-list read")
        refuse_unless(kind == "recovered", f"identity_{kind}", "an absent or ambiguous lookup is no identity")
        terms = self.ctx.terms
        refuse_unless(terms.listing_complete is True and terms.listing_settle_s is not None, "listing_unproved",
                      "no complete listing with a stated visibility bound (Q-M10)")
        settle, t0, previous = ceil_int(terms.listing_settle_s), self.ctx.t0_s, self.capture(FILES["J0"])
        for index, read in enumerate(reads):
            matches = _boundary(self.readers, "app_list", tuple, self.raw(read), self.ctx.app_name, self.ctx.t0_utc)
            refuse_unless(all(type(m) is AppMatch and _strings(m.app_id, m.app_name, m.created_utc) for m in matches),
                          "boundary_invalid", "the App-list reader returned another type")
            refuse_unless(len(matches) == 1, "identity_ambiguous", "a read does not hold exactly one match")
            match = matches[0]
            refuse_unless(match.app_id == doc["app_id"] and match.app_name == self.ctx.app_name
                          and utc_seconds(match.created_utc, "created") >= t0 - PROVIDER_CLOCK_TOLERANCE_S,
                          "lookup_invalid", "a read's match is not this J0's App")
            capture = self.capture(read)
            refuse_unless(capture.sequence > previous.sequence
                          and capture.utc_s >= previous.utc_s + (settle if index else 0), "lookup_timing",
                          "the App-list reads are not ordered after J0 and Z_list apart")
            previous = capture
        self.app_id, self.identity_name, self.identity_source = doc["app_id"], name, "lookup"
        return [FILES["J0"], *reads, name]

    # -- the live path (J3 to J5, N-4) --

    def chain(self) -> list[str]:
        """The live path up to the placed state, each record bound to its predecessor and the frame facts
        re-derived from J3's saved bytes. Gaps elsewhere do not stop it; the grants that need no gap check that."""
        if self.chained is not None:
            return self.chained
        self.need("j0")
        names = [FILES["J0"], *self.process_record()]
        last = self.state.last
        if last in ("J2", "J3", "J3V", "J5"):
            self.need("identity")
            refuse_unless(self.identity_source == "J2", "identity_unbound", "a result follows only a validated J2")
            names.append(FILES["J2"])
        if last in ("J3", "J3V", "J5"):
            names += self.frame_chain(last)
        self.chained = names
        return names

    def frame_facts(self) -> tuple[dict, dict | None]:
        """J3 and its saved frame alone (N-4): J3 bound to the validated J2, the saved file the one J3 recorded under
        the context's F_cap, and the validation re-derived from its bytes with the exact weight length. It does not
        depend on whether J3v or J5 are valid receipts (N-3). The recorded length is decided against F_cap before any
        read; only a received frame within F_cap is kept, and an over-cap frame is streamed and hashed only (F-H)."""
        if self.facts is None:
            self.need("identity")
            cap = self.ctx.lifecycle.f_cap
            j3 = self.checked("J3", check_j3)
            refuse_unless(self.identity_source == "J2" and j3["j2_sha256"] == self.sha(FILES["J2"]), "j3_unbound",
                          "J3 does not follow this J2")
            fresh = None
            if j3["disposition"] != "not_bytes":
                received = j3["disposition"] == "received"
                refuse_unless(received == (j3["frame_length"] <= cap), "j3_unbound",
                              "J3's recorded length does not match its disposition under this F_cap")
                ok, data = matches_identity(self.journal / j3["file"]["relative"], j3["file"],
                                            limit=cap if received else None)
                refuse_unless(ok, "j3_unbound", "the saved frame is not the one J3 recorded")
                if received:
                    _, fresh = frame_validation(data, f_cap=cap, weights_length=self.ctx.weights_length,
                                                run_id=self.ctx.run_id, fit=self.ctx.fit)
            self.facts = (j3, fresh)
        return self.facts

    def frame_chain(self, last: str) -> list[str]:
        run_id, fit = self.ctx.run_id, self.ctx.fit
        j3, fresh = self.frame_facts()
        names = [FILES["J3"]]
        if last == "J3":
            return names
        j3v = self.checked("J3V", check_j3v)
        expected = {"schema": SCHEMAS["J3V"], "run_id": run_id, "fit": fit, "j3_sha256": self.sha(FILES["J3"]),
                    **(fresh or {})}
        refuse_unless(fresh is not None and _same(j3v, expected), "j3v_unverified",
                      "J3v is not what the saved frame re-derives")
        self.validation = fresh["frame"]
        names.append(FILES["J3V"])
        if last == "J3V":
            return names
        j5 = self.checked("J5", check_j5)
        refuse_unless(fresh["outcome"] == "weights_valid", "j5_unverified", "only a weights frame is published")
        digests = expected_outputs(fresh["frame"], fit)
        refuse_unless(j5["j3v_sha256"] == self.sha(FILES["J3V"]) and j5["frame_sha256"] == j3["frame_sha256"]
                      and all(j5["outputs"][name]["sha256"] == digest
                              and matches_identity(self.journal / OUTPUTS / name, j5["outputs"][name])[0]
                              for name, digest in digests.items()), "j5_unverified",
                      "J5 does not bind the outputs the saved frame re-derives")
        return [*names, FILES["J5"]]

    def side_records(self) -> list[str]:
        """Recovery listings, observations and the publication state: strict, never an authority of their own."""
        names = []
        for key in ("LIST", "OBS"):
            for n in self.state.numbered[key]:
                name = numbered_name(key, n)
                doc = self.record(name, key)
                if key == "LIST":
                    ok = _number(doc["n"], n) and _names(doc["files"]) and _names(doc["partials"])
                else:
                    ok = (_number(doc["n"], n) and type(doc["note"]) is str and 0 < len(doc["note"]) <= 4096
                          and type(doc["refs"]) is list
                          and all(type(r) is dict and set(r) == {"name", "sha256"} and r["name"] in self.raws
                                  and r == self.ref(r["name"]) for r in doc["refs"]))
                refuse_unless(ok, "record_invalid", "a recovery record is not exact")
                names.append(name)
        if PUBLICATION_STATE in self.state.files and PUBLICATION_STATE not in self.state.survivors:
            doc = self.record(PUBLICATION_STATE, "PUB")
            outputs = doc["outputs"]
            refuse_unless(self.placed("J6") and doc["j6_sha256"] == self.sha(FILES["J6"]) and type(outputs) is dict
                          and set(outputs) == set(output_names(self.ctx.fit))
                          and all(value in PUBLICATION_VALUES for value in outputs.values())
                          and _names(doc["partials"]), "record_invalid", "the publication state is not exact")
            names.append(PUBLICATION_STATE)
        return names

    def _publication(self) -> list[str]:
        refuse_unless(not self.state.gap, "journal_gap", "nothing is published or decided over a journal gap")
        return [*self.chain(), *self.side_records()]

    def _outcome(self) -> list[str]:
        self.need("publication")
        refuse_unless(self.placed("J6"), "outcome_absent", "no J6 is placed")
        j6 = self.checked("J6", check_j6)
        refuse_unless(j6["follows"] == self.state.last and j6["follows_sha256"] == self.sha(FILES[j6["follows"]])
                      and content_ok(j6["outcome"], self.state.last, self.state.docs), "outcome_unbound",
                      "J6 does not bind the validated state it follows")
        self.outcome = j6["outcome"]
        return [*self.memo["publication"].evidence, FILES["J6"]]

    # -- stop, accounting, retention, cost and closure --

    def _stopped(self) -> list[str]:
        self.need("identity")
        rounds = self.state.numbered["J7I"]
        refuse_unless(rounds, "stop_absent", "no stop round is placed")
        outcome, identity = self.grant("outcome"), self.sha(self.identity_name)
        names = list(self.memo["identity"].evidence)
        for n in rounds:
            name = numbered_name("J7I", n)
            doc = self.record(name, "J7I")
            if doc["branch"] == "after_outcome":
                branch = outcome.granted and doc["outcome_sha256"] == self.sha(FILES["J6"])
            else:                                                  # the bounded safety stop of B3
                branch = doc["branch"] == "safety" and doc["outcome_sha256"] is None and not outcome.granted
            refuse_unless(_number(doc["round"], n) and doc["app_id"] == self.app_id
                          and doc["identity_sha256"] == identity and branch, "stop_unbound",
                          "a stop intent does not bind its identity and branch")
            names.append(name)
        previous = FILES["J0"]                                     # F-F: the captured order of every stop observation
        for n in rounds:
            intent = numbered_name("J7I", n)
            refuse_unless(self.follows(intent, previous), "stop_timing",
                          "a stop intent was not captured after J0 and the previous round")
            previous = intent
            if n in self.state.numbered["J7R"]:
                raw = numbered_name("J7R", n)
                refuse_unless(self.follows(raw, intent), "stop_timing",
                              "a stop observation was not captured after its own intent")
                previous = raw
        if self.placed("J8U"):
            self.check_j8u(rounds)
            raise RehearsalRefusal("stop_unproved", "the stop was not proved after the allowed rounds")
        refuse_unless(self.placed("J8"), "stop_absent", "no stop proof is placed")
        last, j8 = rounds[-1], self.record(FILES["J8"], "J8")
        intent, raw = numbered_name("J7I", last), numbered_name("J7R", last)
        refuse_unless(self.follows(FILES["J8"], raw), "stop_timing", "J8 was not captured after the stop observation")
        refuse_unless(_number(j8["round"], last) and j8["intent_sha256"] == self.sha(intent)
                      and j8["raw_sha256"] == self.sha(raw) and j8["app_id"] == self.app_id
                      and j8["identity_sha256"] == identity, "stop_unbound",
                      "J8 does not bind the last round's intent, its raw evidence and the identity")
        proof = _boundary(self.readers, "stopped", StopProof, self.raw(raw), self.app_id)
        refuse_unless(proof.app_id == self.app_id and proof.stopped is True, "stop_unproved",
                      "the stop evidence does not show this App stopped")
        return [*names, raw, FILES["J8"]]

    def check_j8u(self, rounds: Sequence[int]) -> None:
        doc = self.record(FILES["J8U"], "J8U")
        raws = [{"round": n, "sha256": self.sha(numbered_name("J7R", n))
                 if n in self.state.numbered["J7R"] else None} for n in rounds]
        refuse_unless(_same(doc["intents"], [self.sha(numbered_name("J7I", n)) for n in rounds])
                      and _same(doc["raws"], raws) and type(doc["reason"]) is str and 0 < len(doc["reason"]) <= 256,
                      "stop_unbound",
                      "J8U does not bind every intent and every raw, missing ones as null")

    def stream_markers(self, streams: Sequence[str]) -> list[str]:
        lines, total = [], 0
        for name in streams:
            raw = self.raw(name)
            total += len(raw)
            refuse_unless(total <= self.ctx.lifecycle.n_total * OUTPUT_CAP, "stream_too_large",
                          "the captured output exceeds N_total * G_cap")
            try:
                lines.extend(raw.decode("utf-8").split("\n"))
            except UnicodeDecodeError:
                raise RehearsalRefusal("stream_invalid", "a captured output stream is not UTF-8") from None
        return marker_lines_from(lines, MARKER_PREFIX)

    def delivering_marker(self) -> dict | None:
        """I-3 with N-3: the delivering attempt's marker from J3 and its saved frame alone, whatever the publication
        receipts. Nothing recorded (no J3 and no frame folder): no delivery. A recorded result that is not one placed
        J3 withholds accounting (``delivery_unresolved``); no delivery is assumed or dropped."""
        recorded = "J3" in self.state.events or any(f"{folder}/" in self.state.files for folder in (RECEIVED, REFUSED))
        if not recorded:
            return None
        refuse_unless(self.placed("J3"), "delivery_unresolved", "a recorded result is not one placed J3")
        _, fresh = self.frame_facts()
        return None if fresh is None or fresh["frame"] is None else fresh["frame"]["marker"]

    def _accounted(self) -> list[str]:
        refuse_unless(self.ctx.admission_raw is None, "strict_not_for_limited",
                      "a limited_b fit never reaches the strict accounting, retention, cost or closure (R6-4)")
        self.need("stopped")
        refuse_unless(self.placed("J9"), "inventory_absent", "no J9 is placed")
        doc = self.record(FILES["J9"], "J9")
        reads = [numbered_name("J9R", n) for n in self.state.numbered["J9R"]]
        streams = [numbered_name("STREAM", n) for n in self.state.numbered["STREAM"]]
        refuse_unless(doc["j8_sha256"] == self.sha(FILES["J8"]) and doc["reads"] == [self.ref(r) for r in reads]
                      and doc["streams"] == [self.ref(s) for s in streams], "inventory_unbound",
                      "J9 does not bind J8, every inventory read and every captured stream")
        life, terms = self.ctx.lifecycle, self.ctx.terms
        settle, previous = ceil_int(terms.inventory_settle_s), self.capture(FILES["J8"])
        for read in reads:
            capture = self.capture(read)
            refuse_unless(capture.sequence > previous.sequence and capture.utc_s >= previous.utc_s + settle
                          and capture.utc_s >= self.ctx.t0_s + life.horizon_s, "inventory_timing",
                          "an inventory read is not after J8 + Z, after t0 + H and Z after the previous read")
            previous = capture
        markers = self.stream_markers(streams)
        refuse_unless(doc["marker_lines"] == markers, "inventory_unbound", "J9's marker lines are not the streams'")
        delivering = self.delivering_marker()
        normalized = [_boundary(self.readers, "inventory", bytes, self.raw(read)) for read in reads]
        expected = expected_for(run_id=self.ctx.run_id, fit=self.ctx.fit, app_id=self.app_id, function_call_id=None,
                                t0_utc=self.ctx.t0_utc, lifecycle=life, terms=terms, billing=self.readers.billing)
        core = inventory_record(normalized, expected, markers, delivering)
        refuse_unless(_same(core, doc["core"]), "inventory_unbound", "J9 is not the record its evidence derives")
        self.inventory = core
        return [*self.memo["stopped"].evidence, *streams, *reads, FILES["J9"]]

    def _retention(self) -> list[str]:
        self.need("accounted")
        refuse_unless(self.placed("J10"), "retention_absent", "no J10 is placed")
        doc = self.record(FILES["J10"], "J10")
        raws, items = [numbered_name("J10R", n) for n in self.state.numbered["J10R"]], doc["items"]
        refuse_unless(doc["j9_sha256"] == self.sha(FILES["J9"]) and type(items) is list
                      and [item.get("item") if type(item) is dict else None for item in items] == list(RETENTION_ITEMS),
                      "retention_unbound", "J10 does not bind J9 and close exactly the retained items")
        used, now = set(), None
        for item in items:
            ref = item.get("raw")
            refuse_unless(set(item) == {"item", "raw", "closed_by"} and type(ref) is dict and ref.get("name") in raws
                          and ref == self.ref(ref["name"]) and item["closed_by"] in CLOSED_BY, "retention_unbound",
                          "a retention item does not name its exact evidence")
            used.add(ref["name"])
            proof = _boundary(self.readers, "retention", RetentionProof, self.raw(ref["name"]), item["item"])
            refuse_unless(proof.item == item["item"] and proof.closed_by == item["closed_by"]
                          and (proof.end_utc is not None) == (proof.closed_by == "retention_end_passed"),
                          "retention_unproved", "the evidence does not close the item as recorded")
            if proof.end_utc is not None:
                now = self.now() if now is None else now
                refuse_unless(utc_seconds(proof.end_utc, "retention end") <= now, "retention_open",
                              "an item's retention has not ended by the trusted clock")
        refuse_unless(used == set(raws), "retention_unbound", "a retention evidence file is not referenced")
        return [*self.memo["accounted"].evidence, *raws, FILES["J10"]]

    def _cost(self) -> list[str]:
        self.need("retention")
        refuse_unless(self.placed("J11"), "cost_absent", "no J11 is placed")
        doc = self.record(FILES["J11"], "J11")
        refuse_unless(doc["j9_sha256"] == self.sha(FILES["J9"]) and doc["j10_sha256"] == self.sha(FILES["J10"])
                      and doc["evidence"] == self.ref(FILES["J11C"]) and doc["run_ledger"] == self.ref(FILES["J11L"]),
                      "cost_unbound", "J11 does not bind J9, J10 and its cost and run evidence")
        evidence = _boundary(self.inputs, "cost", CostEvidence, self.raw(FILES["J11C"]))
        refuse_unless(isinstance(evidence.items, Mapping) and type(evidence.recorded_utc) is str, "boundary_invalid",
                      "the cost evidence is not itemized with a recorded time")
        core = reconcile_cost(self.inventory, dict(evidence.items), terms_basis=self.ctx.terms.basis_record(),
                              rate_usd_per_s=self.ctx.envelope.rate_usd_per_s,
                              rounding_usd=self.ctx.terms.cost_rounding_usd)
        refuse_unless(_same(core, doc["core"]), "cost_unbound", "J11 is not the reconciliation its evidence derives")
        self.within_envelope(core)
        recorded = utc_seconds(evidence.recorded_utc, "cost recorded")
        ends = [utc_seconds(entry["end_utc"], "end") for entry in self.inventory["entries"]]
        refuse_unless(recorded >= max(ends, default=self.ctx.t0_s)
                      and recorded >= self.capture(FILES["J10"]).utc_s, "cost_timing",
                      "the cost was recorded before the last charged end or the retention closure")
        refuse_unless(recorded <= self.capture(FILES["J11"]).utc_s <= self.now(), "cost_timing",
                      "the cost is dated after J11's capture, or J11 after the trusted clock")     # N-1
        money = _boundary(self.inputs, "run_money", RunMoney, self.raw(FILES["J11L"]))
        refuse_unless(type(money.prior_actual_usd) is tuple and type(money.outstanding_usd) is tuple,
                      "boundary_invalid", "the run's money is not two tuples")
        values = [decimal_term(value, "run money") for value in (*money.prior_actual_usd, *money.outstanding_usd)]
        with localcontext() as context:
            context.prec = 60
            total = sum(values, Decimal(0)) + Decimal(core["actual_total_usd"])
        refuse_unless(total <= USD_CEILING, "envelope_breach",
                      "the run's actual and outstanding charges with this fit's exceed US$5.00")
        self.cost_core = core
        if self.ctx.terms.basis == BASIS_M4:
            self.assumption_report = self._assumption_report()
        return [*self.memo["retention"].evidence, FILES["J11C"], FILES["J11L"], FILES["J11"]]

    def _assumption_report(self) -> dict:
        """D-4 from the validated J9 inventory and J11 cost core only, each row bound to that record's SHA-256: the
        observed causes, the attempts (an absolute N_w only) and any charged retention or other fee. Every other term
        stays NOT_OBSERVABLE."""
        t, j9, j11 = self.ctx.terms, self.sha(FILES["J9"]), self.sha(FILES["J11"])
        causes = sorted({entry["termination_cause"] for entry in self.inventory["entries"]})
        observations = {"termination_causes": {"observed": causes, "evidence_sha256": j9}}
        if t.window_kind == "absolute":
            observations["n_w"] = {"observed": self.inventory["attempts"], "evidence_sha256": j9}
        items = self.cost_core["billed_items_usd"]
        for item, term in (("retention", "retention_usd"), ("other_fees", "other_fees_usd")):
            if item in items:
                observations[term] = {"observed": items[item], "evidence_sha256": j11}
        return assumption_report(t, observations)

    def within_envelope(self, core: Mapping[str, Any]) -> None:
        """F-A: the fit's actual charges within its admitted envelope. The compute item may differ from billed seconds
        times r by the stated rounding; that allowance never extends the envelope's total. A breach is terminal: the
        fit is never closed, and its records stay as they are."""
        env, items = self.ctx.envelope, core["billed_items_usd"]
        refuse_unless(set(items) <= set(COST_ITEMS), "cost_item_unmapped", "a charged item has no admitted bound")
        rounding = self.ctx.terms.cost_rounding_usd
        within = (Decimal(core["billed_seconds"]) <= env.lifecycle.x_f_s
                  and all(Decimal(value) <= getattr(env, COST_ITEMS[name]) + (rounding if name == "compute" else 0)
                          for name, value in items.items())
                  and Decimal(core["actual_total_usd"]) <= env.total_usd)
        refuse_unless(within, "envelope_breach", "the fit's actual charges exceed its admitted envelope")

    def _closed(self) -> list[str]:
        refuse_unless(not self.state.partials, "partials_unresolved",       # first: the scan also unplaces J12
                      "a verified closure needs no partial anywhere in the journal")
        self.need("outcome")
        self.need("cost")
        refuse_unless(self.outcome not in NO_CLOSURE_OUTCOMES, "provider_terms_contradicted",
                      "a contradicted fit is terminal and never closed")
        refuse_unless(self.assumption_report is None or self.assumption_report["terminal"] is None,
                      "provider_terms_contradicted", "an observation contradicts an M-4 assumption: terminal")
        refuse_unless(not self.state.gap, "journal_gap", "a verified closure needs no gap")
        refuse_unless(self.placed("J12"), "closure_absent", "no J12 is placed")
        doc = self.record(FILES["J12"], "J12")
        refuse_unless(all(doc[f"{key.lower()}_sha256"] == self.sha(FILES[key])
                          for key in ("J0", "J6", "J8", "J9", "J10", "J11"))
                      and doc["reconciled"] == self.ref(FILES["J12R"])
                      and doc["terms"] == self.ctx.terms.basis_record(), "closure_unbound",
                      "J12 does not bind every validated record, the reconciled ledger row and the terms basis")
        row = _boundary(self.inputs, "reconciled_row", ReconciledRow, self.raw(FILES["J12R"]))
        refuse_unless(_strings(row.run_id, row.wave_id, row.actual_usd, row.recorded_utc)
                      and (row.run_id, row.wave_id) == (self.ctx.run_id, self.ctx.wave_id)
                      and decimal_term(row.actual_usd, "reconciled") == Decimal(self.cost_core["actual_total_usd"]),
                      "closure_unbound", "the reconciled row is not this wave's actual total")
        recorded = utc_seconds(row.recorded_utc, "reconciled recorded")
        refuse_unless(recorded >= self.capture(FILES["J11"]).utc_s, "closure_timing",
                      "the wave was reconciled before J11")
        now, utc, horizon = self.now(), utc_seconds(doc["utc"], "closure utc"), self.ctx.t0_s + self.ctx.lifecycle.horizon_s
        refuse_unless(utc <= now, "closure_future_dated", "J12 is dated after the trusted clock")
        refuse_unless(utc > horizon and now > horizon and utc >= recorded, "closure_timing",
                      "a closure lies after t0 + H and after the reconciled row")
        return [*self.memo["outcome"].evidence, *self.memo["cost"].evidence, FILES["J12R"], FILES["J12"]]

    # -- the limited path (R6-1 to R6-5) --

    def limited_reads(self) -> tuple[PiRead, ...]:
        """The complete accepted read set of this fit from the ``pi_reads`` boundary; a caller never selects it."""
        self.advancing()
        if self.reads is None:
            refuse_unless(self.ctx.admission_raw is not None, "limited_not_accepted", "a strict fit has no limited reads")
            self.need("identity")
            raws = _boundary(self.inputs, "pi_reads", tuple, self.ctx.run_id, self.ctx.fit)
            pins = _boundary(self.inputs, "read_pins", tuple, self.ctx.run_id, self.ctx.fit)
            self.reads = read_pi_reads(raws, pins, run_id=self.ctx.run_id, fit=self.ctx.fit, app_id=self.app_id)
        return self.reads

    def closure_basis(self) -> tuple[Callable[[str], dict], PiRead]:
        """Everything J12L rests on, except J12L: the outcome (never a no-closure one), the stop, no gap, the first
        post-stop read taken after the captured stop (at whatever actual time, N-1), the observed attempts and money
        that PASSes every bound, and a capture log with no faulted tail (R6-S5). Returns the record builder for a
        publication time and the closing read; a worker whose snapshot changed refuses (R6-S1)."""
        self.advancing()
        self.need("outcome")
        refuse_unless(self.outcome not in NO_CLOSURE_OUTCOMES, "provider_terms_contradicted",
                      "a contradicted fit is terminal and never closed")
        self.need("stopped")
        refuse_unless(not self.state.gap, "journal_gap", "a limited closure needs no gap")
        self.intact_log()
        reads = self.limited_reads()
        refuse_unless(reads, "cost_read_absent", "the first post-stop PI read is not on record: held")
        first = reads[0]
        refuse_unless(first.read_s >= self.capture(FILES["J8"]).utc_s, "cost_timing",
                      "the closing read was taken before the stop was captured")
        refuse_unless(first.recorded_s <= self.now(), "cost_timing", "the read is recorded after the trusted clock")
        life, terms, env = self.ctx.lifecycle, self.ctx.terms, self.ctx.envelope
        status, code = money_check(first, env, terms.cost_rounding_usd)
        refuse_unless(status != BREACH, code or "envelope_breach", "the closing read confirms a monetary breach")
        refuse_unless(status != INDETERMINATE, "cost_indeterminate",
                      "the closing read cannot show it is within every bound: held for an adequate observation")
        streams = [numbered_name("STREAM", n) for n in self.state.numbered["STREAM"]]
        attempts = observed_attempts(self.stream_markers(streams), self.delivering_marker(), run_id=self.ctx.run_id,
                                     fit=self.ctx.fit, n_total=life.n_total)
        refs = [self.ref(name) for name in streams]
        shas = {key: self.sha(FILES[key]) for key in ("J0", "J6", "J8")}

        def build(utc: str) -> dict:
            return closure_record(run_id=self.ctx.run_id, fit=self.ctx.fit, j0_sha256=shas["J0"],
                                  j6_sha256=shas["J6"], j8_sha256=shas["J8"], streams=refs, attempts=attempts,
                                  n_total=life.n_total, x_f_s=life.x_f_s, read=first, envelope=env,
                                  rounding_usd=terms.cost_rounding_usd, terms_basis=terms.basis_record(), utc=utc)
        return build, first

    def _closed_limited(self) -> list[str]:
        refuse_unless(self.ctx.admission_raw is not None, "limited_not_accepted", "only a J0 /3 limited_b fit closes limited")
        refuse_unless(not self.state.partials, "partials_unresolved", "a limited closure needs no partial anywhere")
        build, first = self.closure_basis()
        refuse_unless(self.placed("J12L"), "closure_absent", "no J12L is placed")
        raw = self.raw(FILES["J12L"])
        doc = parse_strict(raw, limit=RECORD_MAX, canonical=True)
        refuse_unless(type(doc) is dict and type(doc.get("utc")) is str and raw == canonical_bytes(
            build(doc["utc"]), newline=True), "closure_unbound", "J12L is not the record its validated inputs derive")
        utc, captured = utc_seconds(doc["utc"], "closure utc"), self.capture(FILES["J12L"]).utc_s
        refuse_unless(utc > self.ctx.t0_s + self.ctx.lifecycle.horizon_s and utc >= first.recorded_s,
                      "closure_timing", "J12L is published before t0 + H or before the closing read was recorded")
        refuse_unless(utc <= captured <= self.now(), "closure_timing",
                      "J12L was captured before its own time or after the trusted clock: never backdated")
        self.closure_utc = doc["utc"]
        return [*self.memo["outcome"].evidence, *self.memo["stopped"].evidence, FILES["J12L"]]

    def post_closure_doc(self, n: int, previous_sha256: str) -> dict:
        self.advancing()
        reads, env = self.limited_reads(), self.ctx.envelope
        return post_closure_record(run_id=self.ctx.run_id, fit=self.ctx.fit, n=n,
                                   j12l_sha256=self.sha(FILES["J12L"]), previous_sha256=previous_sha256,
                                   read=reads[n], envelope=env, rounding_usd=self.ctx.terms.cost_rounding_usd,
                                   liability_after_usd=liability(env.total_usd, reads[:n + 1]))

    def _post_closure(self) -> list[str]:
        """Each placed PCC n is the exact record of read n + 1 after J12L, chained to its predecessor and captured
        after the read was recorded. Reads not yet recorded are pending, never dropped."""
        self.need("closed_limited")
        reads = self.limited_reads()
        names = [numbered_name("PCC", n) for n in self.state.numbered["PCC"]]
        refuse_unless(len(names) < len(reads), "post_closure_unbound", "a post-closure record names no accepted read")
        previous = self.sha(FILES["J12L"])
        for n, name in enumerate(names, 1):
            refuse_unless(self.raw(name) == canonical_bytes(self.post_closure_doc(n, previous), newline=True),
                          "post_closure_unbound", "a post-closure record is not the exact record of its read")
            refuse_unless(self.capture(name).utc_s >= reads[n].recorded_s, "post_closure_timing",
                          "a post-closure record was captured before its read was recorded")
            previous = self.sha(name)
        return [*self.memo["closed_limited"].evidence, *names]

    def limited_summary(self) -> dict | None:
        """The fit's limited state for the advancement checks: its run, allocation, M-5 pin, admitting J0 and record
        and the first fit's state it was admitted on (R6-S4); every accepted read with its three-valued check, R_f and
        L_f (``None`` when unbounded), the first confirmed breach of any read (recorded or not), whether any read is
        indeterminate, how many reads still lack their record and the capture log's sticky fault (R6-S5). None when the
        fit is strict or the read set is unavailable: every advancement that needs it holds. The authority keeps it as
        canonical bytes (R6-S2)."""
        if self.ctx.admission_raw is None:
            return None
        try:
            reads = self.limited_reads()
            self.capture_chain()
        except RehearsalRefusal:
            return None
        env, rounding, block = self.ctx.envelope, self.ctx.terms.cost_rounding_usd, self.ctx.limited
        closed, post = self.memo["closed_limited"], self.memo["post_closure"]
        published = [numbered_name("PCC", n) for n in self.state.numbered["PCC"]] if post.granted else []
        checks = [money_check(read, env, rounding) for read in reads]
        bound = liability(env.total_usd, reads)
        return {
            "fit": self.ctx.fit, "run_id": self.ctx.run_id, "allocation_id": block["allocation"]["allocation_id"],
            "m5_sha256": block["allocation"]["m5_sha256"], "j0_sha256": sha256_hex(self.ctx.j0_bytes()),
            "admission_sha256": self.ctx.evidence["admission_sha256"], "app_id": self.app_id, "prior": block["prior"],
            "capture_fault": self.capture_fault, "closed": closed.granted, "closure_reason": closed.reason,
            "j12l_sha256": self.sha(FILES["J12L"]) if closed.granted else None, "j12l_utc": self.closure_utc,
            "reads": [{
                **read.ref(), "displayed_total_usd": format(read.total, "f"),
                "display_unit_usd": None if read.unit is None else format(read.unit, "f"),
                "upper_usd": None if read.upper is None else format(read.upper, "f"), "check": status}
                for read, (status, _) in zip(reads, checks)],
            "post_closure": [self.sha(name) for name in published],
            "post_closure_valid": closed.granted and post.granted,
            "pending": len(reads) - 1 - len(published) if closed.granted else len(reads),
            "reservation_usd": format(reservation(env.total_usd), "f"),
            "liability_usd": None if bound is None else format(bound, "f"),
            "contradiction": next((code for status, code in checks if status == BREACH), None),
            "indeterminate": any(status == INDETERMINATE for status, _ in checks)}


# ---- the writers that need an authority (the lock is re-read and the authority computed for each call) ----

def _authorized(paths: FitPaths, own: LockHandle, context: FitContext, inputs: CheckedInputs,
                readers: ProviderReaders) -> Authority:
    return _authorized_work(paths, own, context, inputs, readers)[0]


def _authorized_work(paths: FitPaths, own: LockHandle, context: FitContext, inputs: CheckedInputs,
                     readers: ProviderReaders) -> tuple[Authority, _Authorizer]:
    refuse_unless(getattr(context, "checked", None) is not _STOP_ONLY, "stop_scope_only",
                  "a stop-only recovery context authorizes no writer")      # G-1: before the lock or any work
    if type(context) is FitContext:
        _check_paths(paths, context)
    require_lock(paths, own)
    return _authorize(paths, context, inputs, readers)


def _require(authority: Authority, name: str) -> None:
    grant = authority.grants[name]
    refuse_unless(grant.granted, grant.reason or f"{name}_withheld", f"{name} is withheld")


def record_received(paths: FitPaths, *, own: LockHandle, context: FitContext, inputs: CheckedInputs,
                    readers: ProviderReaders, received: Any) -> tuple[bytes, dict]:
    """Step 2: before any parsing, save the received object exclusively and write J3 with only observed facts. A
    frame over the context's F_cap is saved under ``refused/`` and never parsed; an object that is not bytes saves
    nothing."""
    authority = _authorized(paths, own, context, inputs, readers)
    _require(authority, "publication")
    refuse_unless(authority.state.last == "J2" and "J6" not in authority.state.events, "journal_gap",
                  "a result is recorded only after a validated J2 and before any outcome")
    journal, f_cap = paths.journal, context.lifecycle.f_cap
    if type(received) is not bytes:
        disposition, saved = "not_bytes", None
    else:
        disposition = "received" if len(received) <= f_cap else "over_cap"
        folder = journal / (RECEIVED if disposition == "received" else REFUSED)
        mkdir_exclusive(folder)                                     # one frame per fit: never exist_ok
        receipt = raw_exclusive(folder / "frame.bin", received)
        saved = {"relative": f"{folder.name}/frame.bin", "bytes": receipt["bytes"], "sha256": receipt["sha256"],
                 "device": receipt["device"], "inode": receipt["inode"], "dir_sync": receipt["dir_sync"]}
    doc = {"schema": SCHEMAS["J3"], "run_id": context.run_id, "fit": context.fit,
           "j2_sha256": authority.snapshot[FILES["J2"]], "disposition": disposition,
           "frame_length": None if saved is None else saved["bytes"],
           "frame_sha256": None if saved is None else saved["sha256"], "file": saved}
    check_j3(doc, run_id=context.run_id, fit=context.fit)
    json_exclusive(journal / FILES["J3"], doc)
    return canonical_bytes(doc, newline=True), doc


def validate_received(paths: FitPaths, *, own: LockHandle, context: FitContext, inputs: CheckedInputs,
                      readers: ProviderReaders, j3_raw: bytes) -> tuple[VerifiedFrame | None, bytes, dict]:
    """Steps 3 to 7 on the saved frame, read back through its J3 identity with the context's F_cap and exact weight
    length (F-D), then J3v. The recorded length is checked against F_cap here, before the read, and the read is limited
    to it (F-H). A refused frame is recorded with its step and reason only: no unparsed field is ever labelled
    validated."""
    authority = _authorized(paths, own, context, inputs, readers)
    _require(authority, "publication")
    state = authority.state
    refuse_unless(state.last == "J3" and "J6" not in state.events and type(j3_raw) is bytes
                  and authority.snapshot[FILES["J3"]] == sha256_hex(j3_raw)
                  and state.docs["J3"]["disposition"] == "received", "journal_gap",
                  "J3 is not the validated received-frame record being validated")
    saved, f_cap = state.docs["J3"]["file"], context.lifecycle.f_cap
    refuse_unless(type(saved["bytes"]) is int and 0 <= saved["bytes"] <= f_cap, "journal_gap",
                  "the received frame J3 recorded is not within this F_cap")
    ok, frame = matches_identity(paths.journal / saved["relative"], saved, limit=f_cap)
    refuse_unless(ok, "journal_gap", "the saved frame is not the one J3 recorded")
    verified, derived = frame_validation(frame, f_cap=context.lifecycle.f_cap, weights_length=context.weights_length,
                                         run_id=context.run_id, fit=context.fit)
    doc = {"schema": SCHEMAS["J3V"], "run_id": context.run_id, "fit": context.fit, "j3_sha256": sha256_hex(j3_raw),
           **derived}
    check_j3v(doc, run_id=context.run_id, fit=context.fit)
    json_exclusive(paths.journal / FILES["J3V"], doc)
    return verified, canonical_bytes(doc, newline=True), doc


def publish(paths: FitPaths, *, own: LockHandle, context: FitContext, inputs: CheckedInputs,
            readers: ProviderReaders, verified: VerifiedFrame, j3v_raw: bytes) -> dict:
    """J4 then J5: the three outputs, each exclusive, re-read and checked over the same domain W, then J5 binding J3v,
    the whole-frame digest and every output's identity. Only the frame the authority re-derived is published."""
    authority = _authorized(paths, own, context, inputs, readers)
    _require(authority, "publication")
    state, validation = authority.state, authority.validation
    refuse_unless(state.last == "J3V" and "J6" not in state.events and type(j3v_raw) is bytes
                  and authority.snapshot[FILES["J3V"]] == sha256_hex(j3v_raw) and validation is not None
                  and validation.get("kind") == "weights", "outputs_invalid",
                  "publication needs this fit's re-derived weights-valid J3v as the last event")
    refuse_unless(type(verified) is VerifiedFrame and verified.kind == "weights" and verified.weights is not None
                  and _same(verified.validation_record(), validation), "outputs_invalid",
                  "only the frame the authority re-derived is published")
    folder = paths.journal / OUTPUTS
    mkdir_exclusive(folder)
    weights_name, header_name, sidecar_name = output_names(context.fit)
    contents = {weights_name: verified.weights, header_name: verified.header_raw,
                sidecar_name: sidecar(verified.header["weights_sha256"], context.fit)}
    receipts = {name: raw_exclusive(folder / name, data) for name, data in contents.items()}
    reread = {}
    for name, receipt in receipts.items():
        ok, data = matches_identity(folder / name, receipt, limit=len(contents[name]))  # F-H: what was just written
        refuse_unless(ok, "outputs_invalid", f"{name} is not the file just published")
        reread[name] = data
    verify_outputs(fit=context.fit, weights_raw=reread[weights_name], header_raw=reread[header_name],
                   sidecar_raw=reread[sidecar_name], verified=verified)
    doc = {"schema": SCHEMAS["J5"], "run_id": context.run_id, "fit": context.fit, "j3v_sha256": sha256_hex(j3v_raw),
           "frame_sha256": state.docs["J3"]["frame_sha256"],
           "outputs": {name: {key: receipt[key] for key in ("bytes", "device", "inode", "sha256")}
                       for name, receipt in receipts.items()}}
    check_j5(doc, run_id=context.run_id, fit=context.fit)
    json_exclusive(paths.journal / FILES["J5"], doc)
    return doc


def write_outcome(paths: FitPaths, *, own: LockHandle, context: FitContext, inputs: CheckedInputs,
                  readers: ProviderReaders, outcome: str, by: str) -> dict:
    """J6, once, after the validated state it names and binding that state's exact bytes; never over a gap and never
    replacing an existing J6."""
    authority = _authorized(paths, own, context, inputs, readers)
    refuse_unless("J6" not in authority.state.events, "journal_outcome_exists", "the fit already has its outcome")
    _require(authority, "publication")
    last = authority.state.last
    doc = {"schema": SCHEMAS["J6"], "run_id": context.run_id, "fit": context.fit, "outcome": outcome, "by": by,
           "follows": last, "follows_sha256": authority.snapshot[FILES[last]]}
    check_j6(doc, run_id=context.run_id, fit=context.fit)
    refuse_unless(content_ok(outcome, last, authority.state.docs), "journal_gap",
                  "the outcome does not match what J3 or J3v recorded")
    json_exclusive(paths.journal / FILES["J6"], doc)
    return doc


def write_publication_state(paths: FitPaths, *, own: LockHandle, context: FitContext, inputs: CheckedInputs,
                            readers: ProviderReaders) -> dict:
    """``06r_publication_state.json``, once, after a validated ``client_lost_during_publication`` J6."""
    authority = _authorized(paths, own, context, inputs, readers)
    _require(authority, "outcome")
    refuse_unless(authority.outcome == "client_lost_during_publication", "journal_gap",
                  "the publication state follows a validated client_lost_during_publication J6")
    weights = authority.validation if authority.validation and authority.validation.get("kind") == "weights" else None
    body = publication_state(paths.journal, authority.state, validation=weights, fit=context.fit)
    doc = {"schema": RECORD_SCHEMAS["PUB"], "run_id": context.run_id, "fit": context.fit,
           "j6_sha256": authority.snapshot[FILES["J6"]], **body}
    json_exclusive(paths.journal / PUBLICATION_STATE, doc)
    return doc


def write_limited_closure(paths: FitPaths, *, own: LockHandle, context: FitContext, inputs: CheckedInputs,
                          readers: ProviderReaders) -> dict:
    """J12L, once (R6-2 to R6-5): ``CLOSED_WITH_UNOBSERVED_PROVIDER_FIELDS`` from the first post-stop PI read, dated by
    the trusted clock after t0 + H and after the read was recorded. It writes no ledger row: R_f stays committed. It rests
    only on the returned authority's final grants (R6-S1): a journal that changed during the authorization refuses
    (``snapshot_changed``) before anything is built or written."""
    authority, work = _authorized_work(paths, own, context, inputs, readers)
    _require(authority, "outcome")
    _require(authority, "stopped")
    refuse_unless(context.admission_raw is not None, "limited_not_accepted", "only a J0 /3 limited_b fit closes limited")
    refuse_unless("J12L" not in authority.state.events, "closure_exists", "the fit already has its limited closure")
    refuse_unless(not authority.state.partials, "partials_unresolved", "a limited closure needs no partial anywhere")
    build, first = work.closure_basis()
    now = work.now()
    refuse_unless(now > context.t0_s + context.lifecycle.horizon_s and now >= first.recorded_s, "closure_timing",
                  "a limited closure lies after t0 + H and after the closing read was recorded")
    doc = build(_utc(now))
    json_exclusive(paths.journal / FILES["J12L"], doc)
    return doc


def write_post_closure(paths: FitPaths, *, own: LockHandle, context: FitContext, inputs: CheckedInputs,
                       readers: ProviderReaders) -> dict:
    """The next PCC, appended for the oldest accepted read that has none. A contradiction is recorded, never
    hidden; J12L and any earlier PCC or completion record stay as they are."""
    authority, work = _authorized_work(paths, own, context, inputs, readers)
    _require(authority, "post_closure")
    n = len(authority.state.numbered["PCC"]) + 1
    refuse_unless(n < len(work.limited_reads()), "post_closure_absent", "every accepted read already has its record")
    previous = authority.snapshot[numbered_name("PCC", n - 1) if n > 1 else FILES["J12L"]]
    doc = work.post_closure_doc(n, previous)
    json_exclusive(paths.journal / numbered_name("PCC", n), doc)
    return doc


def orphan_status(ledger_rows: Sequence[Mapping[str, str]], authority: Authority | None, *, run_id: str,
                  fit: str) -> str | None:
    """L1 without a durable J0 is the orphan of section 5.7: preserved, never prepared or resubmitted automatically.
    A present but unvalidated J0 is ``j0_unvalidated``: kept, no orphan conclusion and no disposal. ``None`` means only
    that the fit is not classified as an orphan; it never refunds or releases the consumed submission."""
    check_run_fit(run_id, fit)
    if not fit_rows(ledger_rows, run_id, fit):
        return None
    if authority is None or "J0" not in authority.state.events:
        return "orphan_reservation"
    refuse_unless(authority.run_id == run_id and authority.fit == fit, "authority_invalid",
                  "the authority is another fit's")
    return None if authority.granted("j0") else "j0_unvalidated"


__all__ = [
    "ADMISSION_SCHEMA",
    "CLOSED_BY",
    "FIELDS",
    "GRANTS",
    "J0_LIMITED_SCHEMA",
    "J0_SCHEMA",
    "LIMITED_GRANTS",
    "RECORD_SCHEMAS",
    "RETENTION_ITEMS",
    "STOP_GRANTS",
    "AppMatch",
    "Authority",
    "Capture",
    "CheckedInputs",
    "CostEvidence",
    "FitContext",
    "Grant",
    "LedgerRow",
    "LimitedAdmission",
    "ProviderReaders",
    "ReconciledRow",
    "RetentionProof",
    "RunMoney",
    "StopProof",
    "authorize",
    "fit_context",
    "limited_preflight",
    "limited_submission_check",
    "limited_use_check",
    "orphan_status",
    "publish",
    "record_received",
    "stop_context",
    "validate_received",
    "write_limited_closure",
    "write_outcome",
    "write_post_closure",
    "write_publication_state",
]
