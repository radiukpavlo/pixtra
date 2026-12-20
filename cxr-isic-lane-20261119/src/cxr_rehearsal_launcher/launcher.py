"""Minimal owned two-fit rehearsal launcher (PI FINAL 1332; SOURCE ONLY; NOT_RUN; UNADOPTED).

It selects the standalone payload P (rehearsal_minimal_payload.py 27482 B / c3857407; Step C replaced Step B's 25275 B
/ 836bd2ff, which had replaced Step A's 23518 B / 2fbd21c6, which had replaced 18404 B / 38c423dd, which commit 6 had
put in place of the earlier 16194 B / 00043fd3) and the app spec A
(rehearsal_app.py 4227 B / 1c8c905d) WITHOUT the old supervisor chain. It reuses only the pinned, byte-identical
LAYOUT modules A, F (rehearsal_frame), rehearsal_terms and budget beside it under ``src/``. It runs as the ONE
action of the Modal client runner:
    python -S -P -B -m cxr_rehearsal_launcher.launcher fit   --run R --fit F --state-dir D
    python -S -P -B -m cxr_rehearsal_launcher.launcher close --run R --fit F --state-dir D

One ``fit`` invocation is one fit, in this order (contract elements (a)-(j) of the Stream 2 DATA, section 8):
  1. refusals before any effect: run and fit; A's exact FUNCTION_SPEC (b); every PI gate (bound by A1b; an unbound
     one is a typed ``gate_unbound`` refusal); the image identity (S3) and the worker SDK identity (S6), both BOUND; the SDK
     version (j); the declared blob limit (S5, f); the payload P by size and SHA-256, loaded as the FILE-mode module
     ``rehearsal_minimal_payload`` (a); the fit-2 precondition (d);
  2. the full US$2.50 reservation through the unchanged ``budget`` code path (i): cap 200, reserve 10, x1.5, ledger
     text exactly ``2.5000``, appended under ``budget.ledger_lock`` and re-read for continuity;
  3. the launch through ONE injectable SDK adapter (c): App, image by ID, the function with A's spec plus
     ``serialized=False`` and ``include_source=True``, ``app.run(detach=True)``, the own App ID recorded, the payload
     re-read (custody), ONE spawn with ``f_cap`` (e), the call ID recorded;
  4. the collect (L6 receiver behind the adapter; the frame bounded by the blob limit and verified with F);
  5. the STOP: the bound own-App AppStop (g) is attempted in ``finally`` on EVERY exit once an App ID is trusted,
     including errors, timeout and interrupt, and its outcome is recorded.
``close`` needs the PI close binding (h). A1b binds it and the six PI gates (see the A1b paragraph below).
Nothing here reads a token, environment variable or credential; the SDK does that inside the adapter.

V3 (review FRESH1, findings 1-3):
  1. the stop-and-record section defers Ctrl-C; an interrupt raised at the stop's version check is retained and the
     stop is still attempted; an interrupt inside the request leaves the outcome unknown (never acknowledged, never
     retried); the disposition is decided before the record, written into it and returned; an unrecordable outcome
     exits 23 with a bounded diagnostic; an interrupted fit exits 24 instead of re-raising;
  2. every blocking SDK operation has an ABSOLUTE deadline (bounded.call_within): launch window, collect window,
     context-exit allowance and stop allowance, all inside HARD_BUDGET_S, which must stay below the runner's
     action_timeout_s; the HTTPS body is read by bounded partial reads (sdk_modal, bounded.read_within);
  3. the ledger append is ATTEMPTED before budget.append_ledger is called and RETURNED only when it returns; any
     fault or interrupt after the attempt leaves a held record (reservation_append_outcome_unknown) with a bounded
     ledger observation, or, if no record can be written, exit 25 with a bounded diagnostic. Nothing is appended
     again, reconciled, rolled back or released.

V4 (review FIXCHECK1 of V3, findings 1-4; PI FINAL 1605):
  1. the outcome-commitment boundary: ``_Fit.commit`` fixes the disposition at the durable record that decides it
     (or at the diagnostic that replaces it); every interrupt after that is LATE (counted in
     ``outcome['late_interrupts']``) and never changes the disposition. A record write that raised is re-read: a
     record that landed commits its own disposition, otherwise exit 23. The CLI keeps the counting handler installed
     after commitment and maps an interrupt that still reaches it to the committed code (or to 20 once an effect
     was attempted); it never reports a pre-effect 24 after an effect;
  2. every abandoned, late or not-started-at-exit SDK operation is an unresolved liability (``_Fit.unresolved``):
     the fit is held (exit 20 at best, never 0, never collect-valid), skips collect, keeps its trusted App ID, still
     stops, and ``close`` refuses ``close_held``;
  3. ONE bounded, read-only own-ID recovery (``_recover_app_id``, RECOVERY_S) on the timeout, fault and interrupt
     paths: a validated ID is persisted (pending) and then the existing single stop-and-record runs; the record says
     ``impossible_without_trusted_app_id`` only when recovery yields no ID;
  4. ``bounded.call_within`` refuses an expired deadline before any worker starts, re-checks it at the worker's
     effect entry, and rejects a completion stamped after the deadline (LateCompletion, a liability);
  FINAL 1605 (option A): every held record carries PI_STOP_INSTRUCTION, and the CLI prints it on exit 20, 22, 23
  or 25. No agent contacts Modal.

V6 (Codex fix-check 2 of V5, findings 1-3):
  1. a record is committed only after its sync POSITIVELY completed (``append_record`` reports it through
     ``on_synced``). A stop-record write whose sync failed or was interrupted before it returned is unconfirmed even
     when its bytes are visible: exit 23 with a bounded diagnostic, the bytes are never rewritten, the stop is never
     resent, and a separate held record (``stop_record_unconfirmed``) keeps the ordinary close from promoting it;
  2. every unsuccessful context exit is an unresolved liability, including a TimeoutError raised by the SDK itself
     (``exit:timeout_raised``) and an interrupt raised by it (``exit:interrupted``), not only the wrapper's
     Abandoned/LateCompletion;
  3. before the no-App-ID commitment, any liability accumulated after the earlier held record (unresolved entries,
     the context-exit status) is persisted in a final held record (``liability_after_held``); if it cannot be
     recorded, exit 23 with the diagnostic.

V7 (Codex fix-check 3 of V6, finding 1): the stop record's chain name is the positive completion witness. The record
  is written to the fit's stage folder (``<fit>.stage``, outside the chain) and gets its chain name only by ONE
  exclusive hard link made after its ``os.fsync`` returned (``append_record(stage=...)``). A failed or interrupted
  write, sync or link leaves no chain record, so the ordinary close refuses ``close_phase`` (and fit 2 refuses
  ``fit1_not_closed_valid``) whether or not the later held marker can be written; the staged bytes stay unrewritten.

V8 (Q-V7-1, option A): the CLOSED record, the only record that admits fit 2 (``precheck``), is staged the same way.
  A failed or interrupted write, sync or link leaves no CLOSED chain record: close refuses ``close_record_unconfirmed``,
  fit 2 refuses ``fit1_not_closed_valid``, the staged bytes are kept, and a later close refuses ``close_unconfirmed``
  (never rewritten, never resent). Every other record either is the staged stop record or admits nothing on its own
  (CLOSURE_V8.md lists each record and its disposition).

V9 (Codex fix-check 4 and reviewer 2 on V8):
  1. close commitment: the CLOSED write runs with Ctrl-C deferred and counted (as the stop record's does), the
     outcome is decided by the witness when an exception surfaces (the chain read exactly as the fit-2 precheck
     reads it), and the commitment reaches the CLI through ``outcome`` with the counting handler held. Close exits 0
     exactly when the CLOSED chain record exists; an exception that surfaces after a link commits instead of
     reporting non-admission. A genuinely unlinked write still refuses ``close_record_unconfirmed``;
  2. stage alias: ``owned_stage`` establishes the stage folder as a separate, real directory before any staged
     create and re-checks it before the link; a symbolic link, junction, reparse point or identity collision (an
     existing path included) refuses ``stage_not_owned``. Retained staged bytes are never deleted or rewritten.

Binding B3 commit 6 (PI FINAL 20261112-0918 Q17 = B and -0945; requests/20261112-074600Z item 4): the worker SDK
identity check moves AFTER the collect. P's marker (schema /2) carries the worker-reported ``worker_sdk_version``,
and every collect record carries it.
  * Normal mode: admission still refuses ``worker_sdk_unbound`` while WORKER_SDK_IDENTITY is OPEN, and a bound
    identity must be in P's version grammar. After the collect, a reported version other than the bound identity
    is collected ``invalid`` with reason ``worker_sdk_mismatch`` (exit 3).
  * Measuring mode (``--measure-worker-sdk``; Bindings.measure_worker_sdk): admitted only while the identity is
    UNBOUND. After a verified frame it records the reported version in a collected record with status ``measured``
    and ends the fit with EXIT_MEASURED (4). That is never a pass: it is not exit 0, and close records it ``invalid``,
    so it never admits fit 2. The App is stopped as on every exit. A later reviewed change binds the identity from
    that record.
The value is WORKER-REPORTED, not provider proof.
Step E (PI FINAL 20261117-1056): WORKER_SDK_IDENTITY is bound to "1.6.1", the version m1host5's measuring fit
recorded in the worker (W-M1R4). R1 and R2 (window W-R, normal mode) compare against it; the measuring slots M1 to
M1R4 now refuse worker_sdk_already_bound, as designed.

A1 (PI FINAL 20261113-0706 condition 1; requests/20261113-051000Z): the exact allowlist of the four fits M1, M2,
R1 and R2, each with its US$2.50 spend line (FIT_ALLOWLIST, bound in DEFAULT_BINDINGS). After the gates and
before any effect, ``check_fit_allowed`` refuses a run id with a hyphen (``run_id_hyphenated``), any other
(run_id, fit) pair (``fit_not_allowlisted``), a pair in the wrong mode (``fit_mode_not_allowlisted``: M1 and M2
run only in the measuring mode, R1 and R2 never), and any admission while a fit chain of any run folder in the
state folder holds a held record (``held_record_present``). The ceiling, the fit-2 rule, the caps and the
reservation are unchanged: each run id has its own ``RH-<run_id>-`` ceiling prefix.
M1R slot (PI FINAL 20261114-1823; requests/20261114-162500Z): ONE more allowlisted pair, (m1host2, convnext_tiny)
on line M1R (US$2.50, measuring mode only), admitted only in its own window W-M1R. Its wave prefix is RH-m1host2-,
so M1's consumed wave RH-m1host-convnext_tiny still refuses ``fit_consumed`` for m1host. LAUNCH_SPEND_FINAL is
unchanged (FINAL 0706); the PI amends 0706 after the merge.
M1R2 slot (PI FINAL 20261115-1126; Step B, option A): ONE more allowlisted pair, (m1host3, convnext_tiny) on line
M1R2 (US$2.50, measuring mode only), admitted only in its own window W-M1R2, with its own wave prefix RH-m1host3-.
P is re-pinned to Step B's diagnostic split of the ID rule codes; LAUNCH_SPEND_FINAL is unchanged (FINAL 0706).
M1R3 slot and Step C (PI FINAL 20261115-1744): ONE more allowlisted pair, (m1host4, convnext_tiny) on line M1R3
(US$2.50, measuring mode only), admitted only in its own window W-M1R3, with its own wave prefix RH-m1host4-. P is
re-pinned to Step C's colon rule. A collect that fails ``result_status`` (the worker's call failed) records the
worker's PayloadRefusal code as ``refusal_code`` in its collect_failed record: one of P's fixed codes
(``P_REFUSAL_CODES``) or ``unrecognized``, never a message or any other value. LAUNCH_SPEND_FINAL is unchanged.
M1R4 slot (PI FINAL 20261116-1022; Step D binds the L6 blob host in sdk_modal.py): ONE more allowlisted pair,
(m1host5, convnext_tiny) on line M1R4 (US$2.50, measuring mode only), admitted only in its own window W-M1R4,
with its own wave prefix RH-m1host5-. P is unchanged; LAUNCH_SPEND_FINAL is unchanged.
A1 FIX1 (requests/20261113-054500Z): ``check_state_liabilities`` also reads every retained staged record (a held
one refuses ``held_record_present``), refuses a non-empty chain whose last record is not CLOSED
(``open_chain_present``), and inspects every run, fit and stage root without following aliases: an alias, a
non-directory, an uninspectable root or an unexpected top-level entry refuses ``state_root_invalid``, and a
malformed staged record refuses ``stage_record_damaged``. A missing fit or stage folder is still an empty chain.

A1b (PI FINALs 20261113-0706 and 20261113-0832, Q32-Q36 = A; requests/20261113-063500Z): the six PI gates and the
PI close witness are bound ONCE, here, to fixed pure verifiers. The PI's per-fit data arrive as a launcher argv
witness: ``fit --pi-witness <JSON>`` and ``close --pi-close-witness <JSON>``. The runner V10 refuses any launch whose
action manifest (argv included) lacks the PI's exact authority line, so the PI's FINAL pins every witness byte.
The verifiers check the window plan (W-M1: M1; W-M2: M2; W-R: R1, then R2; W-M1R: M1R; W-M1R2: M1R2; W-M1R3: M1R3; W-M1R4: M1R4), the container UTC clock inside the
PI's window and within 08:00-22:00 Kyiv (``kyiv_offset``: EET/EEST by the EU rule, no time-zone database), an HG-16
read at most 2 h old (the unchanged reservation guard then decides the credits), the operator label ``op1``, the
token method attestation, the first-use FINAL path, FINAL 0706's sha256 and the allowlist line; for a close, the
PI's cost read, "stopped, 0 running containers" and the own App. They never read a token, an environment variable,
billing, the network or a FINAL file. ``require_gates`` and ``close_fit`` keep a verifier's own typed reason.
A1b FIX1 (requests/20261113-070000Z): one launch deadline pair per fit (``launch_deadlines``: the window end minus
HARD_BUDGET_S, and the HG-16 read plus 2 h) is re-checked before the reservation (typed refusal, no effect), before
open_app and before the run-context entry (no launch; the reservation is held, exit 20) and before the spawn (no
spawn; held, then the existing stop). The close verifier runs before the stage folder is touched and refuses a
read taken before the stop record. A repeated or abbreviated witness option refuses before any effect.
A1b FIX2 (requests/20261113-072000Z): the open_app, entry and spawn workers recheck the deadlines immediately before
their SDK call (``_gated``). Integrator ruling: the binding rule is no provider launch effect after the window end
minus HARD_BUDGET_S; 341 s is a planning margin, not a guarantee. Post-spawn steps (collect, context exit, stop,
records) always run, even past the window end; a stall in local record I/O can carry the final record past it.
M1 call-id fix (requests/20261114-082900Z; FIX1 083400Z): CALL_ID is the shape the modal 1.6.1 client guarantees
(prefix "fc-"), bounded to 1-125 of [A-Za-z0-9_-] (at most 128 in all, as P's marker grammar); a held ``call_id_untrusted`` record carries ``call_id_shape`` (type, length,
prefix flag, character classes), never the value.
M1 call-id FIX2 (requests/20261114-084700Z): the shape's type tag comes from a fixed table of built-in types matched
by identity; any other type, a str subclass included, is "other". No attribute, method or name of a non-str value
or of its class is read, so no user code runs before the hold and the stop.
"""
from __future__ import annotations

import argparse
import calendar
import contextlib
import dataclasses
import hashlib
import importlib.util
import json
import math
import os
import re
import signal
import stat
import sys
import time
import types
from collections.abc import Callable, Mapping
from datetime import UTC, datetime, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol, Self

from cxr_audit.cloud import budget
from cxr_audit.cloud import rehearsal_app as app_spec
from cxr_audit.cloud import rehearsal_frame as frame
from cxr_audit.cloud.rehearsal_terms import (
    CLOUD_CONFIG_SHA256,
    D_CLIENT,
    FIT_USD_CAP,
    FITS,
    FRAME_PREFIX,
    HEADER_MAX,
    USD_CEILING,
    RehearsalRefusal,
    check_run_fit,
    refuse_unless,
    sha256_hex,
)
from cxr_rehearsal_launcher import bounded

SRC_ROOT = Path(__file__).resolve().parents[1]
# The reused LAYOUT modules, byte-identical to root's pi0142_source15_rootfix1 LAYOUT (re-pinned 2026-11-11 11:39Z).
REUSED_PINS = MappingProxyType({
    "cxr_audit/__init__.py": "bb5f2af265f1272f86f091422ef9a2e04947850c1375ab07ff8a2e7e06695ff7",
    "cxr_audit/cloud/__init__.py": "7cfe2ec341f9475ed68f144caa61cc3a32c5b8895fc6f1b14e4edc5681ee7307",
    "cxr_audit/cloud/budget.py": "5123dc1a86451ad3c0027528db4f9d32c01ae46b9bce8f1aed6b320782fe8135",
    "cxr_audit/cloud/rehearsal_app.py": "1c8c905dd2dffcdca05e8ae793d326f4fa13d5ea731ee0a27e99c5ecb572b6ce",
    # commit 6: F accepts the /2 marker (was 5420a3e3992d60250e3c5869d773ad7ac02eb75c236258a305f8593d6d52570c)
    "cxr_audit/cloud/rehearsal_frame.py": "71311be06eef37dc798ba9ece6a48925ddffce973c1abc893963f2243ef43e3d",
    "cxr_audit/cloud/rehearsal_terms.py": "b07cd0e6667b61f52b641da187adee42a00b65554eab9d2e8a02c3df836a538d",
    # commit 6: P reports worker_sdk_version (was 16194 B, 00043fd30bd15d28a4eea47160703e8e125356516205d93b250b03cddf8508b7)
    # Step A: one fixed code per runtime check (was 18404 B, 38c423dd337e16cb61bd2430e323235682495f030f6e2406aa2d1c3e3b7a7630)
    # Step B: the ID rule codes split by rule (was 23518 B, 2fbd21c6623a0be97d6f32952e78ab7dea74be42fcf2b7a008c50e65746a1e41)
    # Step C: the colon rule for the input and call IDs (was 25275 B, 836bd2ff809e723b7d3d324f73523cb1307cb952ec46775a3a029ca84ee1d43a)
    "cxr_audit/cloud/rehearsal_minimal_payload.py":
        "c3857407945b60f55e64c82c85d54ec76f88ff2e8f9b95a0041d9e5967e56b6e",
})

# ---- (a) the payload P ----
PAYLOAD_REL = "cxr_audit/cloud/rehearsal_minimal_payload.py"
PAYLOAD_SIZE = 27482
PAYLOAD_SHA256 = REUSED_PINS[PAYLOAD_REL]
PAYLOAD_MODULE = "rehearsal_minimal_payload"
PAYLOAD_BYTES = 8 * 2**20                          # P's PAYLOAD_BYTES: the 8 MiB counter-block stream

# ---- (c) App constants (supervisor lines 132-135, read 2026-11-11) and the OPEN identities ----
APP_NAME = "cxr-rehearsal"
ENVIRONMENT = "cxr"
IMAGE_ID: str = "im-c6kqIE0ok3hq8vPhGdnC4B"   # S3 BOUND (PI FINAL 20261112-0918 Q17 = B): the observed MODAL_IMAGE_ID
#   of S04 attempt 3, cloud/qualification/S04-train-qualify-20261020T151228Z/report.json line 8 (13845 B, sha256
#   d0498b8242ffe251575d75661286176d6a0c3b0a110c316b4a1ca5d42a46511a; its record.json is 2309 B, sha256
#   4f31ca9a9dbd21b4c5340203e6d67677c9fec2c0eb6bdbd18ff749c029ba02bc). A literal comparison, never an SDK lookup.
WORKER_SDK_IDENTITY: str | None = "1.6.1"   # S6 BOUND (Step E, PI FINAL 20261117-1056): the worker-image SDK
#   identity P's runtime checks need, bound from the in-worker measurement as FINAL 0918 requires: m1host5's
#   03_collected record (W-M1R4, 2026-11-17T08:06:19Z; status "measured", worker_sdk_version "1.6.1"; integrator
#   report requests/20261117-080843Z). Commit 6: in P's version grammar (frame.worker_sdk_version_ok), compared after
#   the collect with the marker's worker-reported worker_sdk_version (a mismatch is collected invalid,
#   worker_sdk_mismatch). Bound, it makes the measuring mode refuse worker_sdk_already_bound.
_IMAGE_ID = re.compile(r"im-[A-Za-z0-9]{1,64}")


def check_image_id(value: Any) -> None:
    """S3: the bound image identity, by exact string comparison only. A missing value stays image_unbound."""
    refuse_unless(type(value) is str, "image_unbound", "no accepted image identity is bound (S3)")
    refuse_unless(_IMAGE_ID.fullmatch(value) is not None and value == IMAGE_ID, "image_mismatch",
                  "the image is not the bound image identity (S3)")

# ---- (j), (e), (f) ----
SDK_VERSION = "1.6.1"                    # the pinned client SDK (PI1151 V4 wheel set); a necessary check only
FRAME_MAX = FRAME_PREFIX + HEADER_MAX + PAYLOAD_BYTES       # 8454160: the largest worker frame
F_CAP = FRAME_MAX                        # the spawn's f_cap: the largest frame, far below P's 256 MiB F_CAP_MAX
F_CAP_MAX = 256 * 2**20
SER_ALLOWANCE = 65536                    # the PI's serialization allowance (PI FINAL 1440 L6-C; child line 313)
BLOB_LIMIT_BYTES = FRAME_MAX + SER_ALLOWANCE  # S5: 8519696, the declared client cap (child L6_BLOB_CAP, line 314)
COLLECT_WINDOW_S = D_CLIENT              # 105 s after the spawn: the client deadline of rehearsal_terms
STOP_TIMEOUT_S = 60.0                    # the supervisor's T_STOP_S (line 128)
# V3-2: absolute wall-clock bounds (DRAFT values for review). Every blocking SDK operation runs under one of them.
LAUNCH_WINDOW_S = 120.0                  # open_app + run-context enter + spawn, from the start of the launch
EXIT_ALLOWANCE_S = 30.0                  # the detached run context's exit; a timeout is recorded, never blocks stop
STOP_GRACE_S = 5.0                       # beyond STOP_TIMEOUT_S before the stop wait is abandoned (stop_unknown)
RECORD_MARGIN_S = 15.0                   # local record writes and process exit
RECOVERY_S = 2.0                         # V4-3: the one bounded, read-only own-ID recovery
STOP_VERSION_S = 2.0                     # V4-2: each of at most two bounded local SDK version reads before the stop
HARD_BUDGET_S = (LAUNCH_WINDOW_S + EXIT_ALLOWANCE_S + COLLECT_WINDOW_S + STOP_TIMEOUT_S + STOP_GRACE_S
                 + RECORD_MARGIN_S + RECOVERY_S + 2 * STOP_VERSION_S)  # 341 s: action_timeout_s must exceed this
APP_ID = re.compile(r"ap-[A-Za-z0-9]{22}")         # rehearsal_minimal APP_ID (line 126)
# M1 call-id fix (requests/20261114-082900Z): the modal 1.6.1 client (wheel sha256 f408ef88...) guarantees only the
# prefix of a FunctionCall id: _object.py:273-277 requires "fc-"; the rest is the server's string, taken unchecked
# (_functions.py:203; Function.spawn takes it at :2227 and hydrates it unchanged at :2229-2231; FIX2 corrects the
# earlier :2186-2192, which is experimental_spawn). The old design pattern fc-[A-Za-z0-9]{22} held M1
# (call_id_untrusted). The id is never
# interpreted here: it is recorded and sent back to the same server in FunctionGetOutputs. So the check only bounds
# it: the prefix, then 1-125 of [A-Za-z0-9_-] (the _BLOB_ID alphabet): no slash, dot, space, control or non-ASCII.
# FIX1 (requests/20261114-083400Z): 125 so that the whole id (at most 128) also satisfies P's marker grammar
# rehearsal_frame._PROVIDER_ID (rehearsal_frame.py:60, at most 128 in all); a longer id holds at once, before collect.
CALL_ID = re.compile(r"fc-[A-Za-z0-9_-]{1,125}")

# ---- (i) the reservation, as rehearsal_minimal lines 90-103 ----
STAGE = "REHEARSAL"
WAVE_PREFIX = "RH"
GPU = "L40S"
CPU_CORES = 4.0
MEMORY_GIB = 16.0
RESERVATION_HOURS = D_CLIENT / 3600
RESERVATION_FIXED_USD = 2.433874
RESERVATION_TEXT = "2.5000"
PINNED_PROFILE = MappingProxyType({
    "rates_date": "2026-10-14", "gpu_usd_per_hour": 1.95, "cpu_usd_per_core_hour": 0.0473,
    "memory_usd_per_gib_hour": 0.008, "cap_usd": 200.0, "safety_factor": 1.5, "storage_reserve_usd": 10.0,
    "credits_only": True,
})
NOTE = "minimal synthetic rehearsal: full per-fit reservation"
CLIENT_LABEL = "cxr_rehearsal_launcher"
COLUMNS = budget.MODAL_LEDGER_COLUMNS
ACTIONS = budget.MODAL_ACTIONS
HEADER_LINE = (",".join(COLUMNS) + "\n").encode("utf-8")
MONEY_FIELDS = ("projected_usd", "actual_usd")
LEDGER_INPUT_MAX = 2**20
CONFIG_INPUT_MAX = 2**20
RECORD_INPUT_MAX = 2**16
LEDGER_NAME = "modal_ledger.csv"
CLOUD_CONFIG_NAME = "cloud.yaml"
_MONEY = re.compile(r"(0|[1-9][0-9]{0,17})(\.[0-9]{1,12})?")
_UTC = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z")
_ORIGIN = re.compile(r"requests/[A-Za-z0-9][A-Za-z0-9._+-]{0,250}\.md")

# ---- the fit record chain ----
RECORD_SCHEMA = "cxr_rehearsal_launcher.fit/1"
RESERVED, HELD, PENDING, SPAWNED = "reserved", "held", "pending", "spawned"
COLLECTED, COLLECT_FAILED, CUSTODY = "collected", "collect_failed", "custody_changed"
MEASURED = "measured"       # commit 6: a collected record's status in measuring mode; never "valid"
STOP_REQUESTED, STOP_UNKNOWN, CLOSED = "stop_requested", "stop_unknown", "closed"
STAGE_SUFFIX = ".stage"     # V7-1/V8: the stop and CLOSED records' stage folder beside the fit folder, never chain

# ---- exit codes ----
EXIT_VALID = 0              # collected valid, stop acknowledged
EXIT_COLLECT_FAILED = 2     # collect failed (incl. timeout, blob over limit), stop acknowledged
EXIT_INVALID = 3            # collected invalid (e.g. payload_over_cap, worker_sdk_mismatch), stop acknowledged
EXIT_MEASURED = 4           # commit 6: measuring mode, the worker SDK version recorded; NEVER a pass; stop acknowledged
EXIT_REFUSED = 10           # refused before any effect, or close refused
EXIT_UNKNOWN = 20           # an effect may have happened without a trusted outcome (held)
EXIT_CUSTODY = 21           # the payload changed after its hash: no spawn; stop acknowledged
EXIT_STOP_UNKNOWN = 22      # the stop was not acknowledged: the PI must stop the App from the dashboard
EXIT_RECORD_FAILED = 23     # a stop outcome could not be recorded durably
EXIT_INTERRUPTED = 24       # V3-1: interrupted; every stop outcome recorded (or interrupted before any effect)
EXIT_LIABILITY_UNRECORDED = 25  # V3-3: a ledger append was attempted but no held record could be written
# PI FINAL 20261111-1605 (Q-CLEANUP-1, option A): the PI's instruction, in every held record and on these exits.
PI_STOP_CODES = (EXIT_UNKNOWN, EXIT_STOP_UNKNOWN, EXIT_RECORD_FAILED, EXIT_LIABILITY_UNRECORDED)
PI_STOP_INSTRUCTION = ('On exit 20, 22, 23 or 25, or a record saying "held", the PI opens the Modal dashboard and '
                       'stops App "cxr-rehearsal" in environment "cxr"; the dashboard read is the stop proof. '
                       'No agent contacts Modal. (PI FINAL 20261111-1605, Q-CLEANUP-1 option A)')
# Ordinary fault families converted to typed records (RehearsalRefusal and TimeoutError are OSError subclasses).
_FAULTS = (OSError, ValueError, TypeError, RuntimeError, LookupError, AttributeError)


# ---- bindings ----

@dataclasses.dataclass(frozen=True)
class GateBinding:
    """A reviewed producer and verifier. ``verify(name, context)`` returns a witness mapping with ``accepted`` True
    (the hg16 witness also carries ``credits_remaining_usd``, the PI's fresh credit read as a decimal string)."""
    producer: str
    verify: Callable[[str, Mapping[str, str]], Any]


PI_GATES = ("operator_a", "pi_window", "hg16", "credential", "first_use", "spend_launch_final")
# Only the PI's decision, through a reviewed source change, may bind a gate. A1b binds all six and the PI close
# witness (GATE_BINDINGS and PI_CLOSE_BINDING, defined after the A1b verifiers below).

# A1: the combined launch/spend FINAL that names the four fits and their spend lines (path and sha256 only; it is
# never read at run time).
LAUNCH_SPEND_FINAL = ("requests/20261113-0706_PI_combined_launch_spend_FINAL_M1_M2_R1_R2_USD10_credits_P_38c423dd"
                      "_three_windows_grant_extended_FINAL.md")
LAUNCH_SPEND_FINAL_SHA256 = "593bf6b2728a98e7e0c930e92e6ef2631e5eccf8fda82a4ea5b0ea65985b3526"
# A1: (run_id, fit) -> its spend line. Every line is US$2.50 (FIT_USD_CAP); R1 and R2 share run "rehearsal" and its
# US$5.00 ceiling. "measuring": M1 and M2 run only in the measuring mode (WORKER_SDK_IDENTITY unbound), R1 and R2
# never. No other pair is admitted. M1R (PI FINAL 20261114-1823): the M1 re-run slot, measuring only, window W-M1R.
# M1R2 (PI FINAL 20261115-1126): the second M1 re-run slot, measuring only, window W-M1R2.
# M1R3 (PI FINAL 20261115-1744): the third M1 re-run slot, measuring only, window W-M1R3.
# M1R4 (PI FINAL 20261116-1022): the fourth M1 re-run slot, measuring only, window W-M1R4.
FIT_ALLOWLIST: Mapping[tuple[str, str], Mapping[str, Any]] = MappingProxyType({
    ("m1host", "convnext_tiny"): MappingProxyType({"line": "M1", "spend_usd": "2.50", "measuring": True}),
    ("m1host2", "convnext_tiny"): MappingProxyType({"line": "M1R", "spend_usd": "2.50", "measuring": True}),
    ("m1host3", "convnext_tiny"): MappingProxyType({"line": "M1R2", "spend_usd": "2.50", "measuring": True}),
    ("m1host4", "convnext_tiny"): MappingProxyType({"line": "M1R3", "spend_usd": "2.50", "measuring": True}),
    ("m1host5", "convnext_tiny"): MappingProxyType({"line": "M1R4", "spend_usd": "2.50", "measuring": True}),
    ("m2sdk", "convnext_tiny"): MappingProxyType({"line": "M2", "spend_usd": "2.50", "measuring": True}),
    ("rehearsal", "convnext_tiny"): MappingProxyType({"line": "R1", "spend_usd": "2.50", "measuring": False}),
    ("rehearsal", "resnet50"): MappingProxyType({"line": "R2", "spend_usd": "2.50", "measuring": False}),
})


@dataclasses.dataclass(frozen=True)
class Bindings:
    gates: Mapping[str, GateBinding | None]
    pi_close: GateBinding | None
    image_id: str | None
    worker_sdk_identity: str | None
    config_loader: Callable[[bytes], Mapping[str, Any]]
    measure_worker_sdk: bool = False   # commit 6: the measuring mode; only the CLI flag --measure-worker-sdk sets it
    # A1: DEFAULT_BINDINGS binds FIT_ALLOWLIST. None SKIPS the allowlist: only the offline test controls, whose
    # gates are all fakes too, may pass it. No production path may construct Bindings with None here.
    fit_allowlist: Mapping[tuple[str, str], Mapping[str, Any]] | None = None
    # A1b: the PI's per-fit witness, set only by the CLI (--pi-witness for fit, --pi-close-witness for close) and
    # passed to the bound verifiers in their context. None refuses there (pi_witness_missing and
    # pi_close_witness_missing).
    pi_witness: str | None = None
    pi_close_witness: str | None = None
    # A1b FIX1 (Codex HIGH 1): anything but False derives the launch deadlines from the pi_window and hg16 witnesses
    # (launch_deadlines) and re-checks them before the reservation and before each provider effect. False SKIPS
    # them: only the offline controls, whose gates are all fakes, may pass it. No production path passes False.
    launch_deadlines: bool = True


# ---- (A1b) the PI gates and the PI close witness (PI FINALs 20261113-0706 and 20261113-0832) ----
A1B_FINALS = "PI FINALs 20261113-0706 and 20261113-0832 (Q32-Q36 = A)"
OPERATOR_LABEL = "op1"   # the operator's LABEL; the name stays in the PI's FINAL-A, never in source
WINDOW_PLAN: Mapping[str, tuple[tuple[str, str], ...]] = MappingProxyType({
    "W-M1": (("m1host", "convnext_tiny"),),
    "W-M2": (("m2sdk", "convnext_tiny"),),
    "W-R": (("rehearsal", "convnext_tiny"), ("rehearsal", "resnet50")),
    "W-M1R": (("m1host2", "convnext_tiny"),),   # PI FINAL 20261114-1823: the M1 re-run slot, alone in its window
    "W-M1R2": (("m1host3", "convnext_tiny"),),  # PI FINAL 20261115-1126: the second M1 re-run slot, alone
    "W-M1R3": (("m1host4", "convnext_tiny"),),  # PI FINAL 20261115-1744: the third M1 re-run slot, alone
    "W-M1R4": (("m1host5", "convnext_tiny"),),  # PI FINAL 20261116-1022: the fourth M1 re-run slot, alone
})
HG16_MAX_AGE_S = 2 * 3600                         # Q35 = A: the PI's credit read is at most 2 h old at fit start
KYIV_OPEN_S, KYIV_CLOSE_S = 8 * 3600, 22 * 3600   # FINAL 0706: every window lies within 08:00-22:00 Kyiv
CREDENTIAL_METHOD = "token_v2"                    # an attestation: the runner's token method V2 hands the token over
PI_WITNESS_MAX = 2048
PI_WITNESS_KEYS = frozenset({"v", "window", "start_utc", "end_utc", "operator", "hg16_usd", "hg16_read_utc",
                             "credential", "first_use", "launch_spend_final_sha256", "run_id", "fit"})
PI_CLOSE_WITNESS_KEYS = frozenset({"v", "run_id", "fit", "app_id", "stopped", "running_containers", "pi_cost_usd",
                                   "read_utc", "origin"})
_PI_FINAL_PATH = re.compile(r"requests/[0-9]{8}-[0-9]{4}[0-9]{0,2}Z?_PI_[A-Za-z0-9_.+-]*_FINAL\.md")
_UTC_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


def _utc_now() -> datetime:
    """The container clock (UTC); the one seam the controls replace."""
    return datetime.now(UTC)


def _parse_utc(value: Any, reason: str) -> datetime:
    refuse_unless(type(value) is str and _UTC.fullmatch(value) is not None, reason, "a time is not UTC ISO-8601")
    try:
        return datetime.strptime(value, _UTC_FORMAT).replace(tzinfo=UTC)
    except ValueError:
        raise RehearsalRefusal(reason, "a time is not a real date and time") from None


def _last_sunday(year: int, month: int) -> int:
    last = calendar.monthrange(year, month)[1]
    return last - (calendar.weekday(year, month, last) + 1) % 7


def kyiv_offset(t: datetime) -> timedelta:
    """Europe/Kyiv without a time-zone database: EET (+02:00), and EEST (+03:00) from 01:00 UTC on the last Sunday
    of March until 01:00 UTC on the last Sunday of October (the EU rule Ukraine follows)."""
    summer = (datetime(t.year, 3, _last_sunday(t.year, 3), 1, tzinfo=UTC) <= t
              < datetime(t.year, 10, _last_sunday(t.year, 10), 1, tzinfo=UTC))
    return timedelta(hours=3 if summer else 2)


def _kyiv_day_seconds(t: datetime) -> tuple[Any, int]:
    local = t + kyiv_offset(t)
    return local.date(), local.hour * 3600 + local.minute * 60 + local.second


def _unique_pairs(items: list[tuple[str, Any]]) -> dict:
    keys = [k for k, _ in items]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate JSON key")
    return dict(items)


def _strict_json(raw: Any, missing: str, invalid: str) -> dict:
    """A1b: one bounded, ASCII, strict JSON object (no duplicate key)."""
    refuse_unless(type(raw) is str and raw != "", missing, "no PI witness was given for this action")
    refuse_unless(len(raw) <= PI_WITNESS_MAX and raw.isascii(), invalid, "the PI witness is too long or not ASCII")
    try:
        doc = json.loads(raw, object_pairs_hook=_unique_pairs)
    except ValueError:
        raise RehearsalRefusal(invalid, "the PI witness is not strict JSON") from None
    refuse_unless(type(doc) is dict, invalid, "the PI witness is not one JSON object")
    return doc


def pi_witness(context: Mapping[str, str]) -> dict:
    """A1b: the fit witness from the gate context: the exact schema, string values, for exactly this run and fit."""
    doc = _strict_json(context.get("pi_witness"), "pi_witness_missing", "pi_witness_invalid")
    refuse_unless(set(doc) == PI_WITNESS_KEYS and type(doc["v"]) is int and doc["v"] == 1
                  and all(type(doc[k]) is str for k in PI_WITNESS_KEYS - {"v"}), "pi_witness_invalid",
                  "the PI witness keys or types are not the A1b schema")
    refuse_unless(doc["run_id"] == context.get("run_id") and doc["fit"] == context.get("fit"),
                  "pi_witness_mismatch", "the PI witness names another run or fit")
    return doc


def _verify_operator(_name: str, context: Mapping[str, str]) -> dict:
    """operator_a: the operator LABEL only (FINAL 0706 condition 2; the name stays in the PI's FINAL-A)."""
    refuse_unless(pi_witness(context)["operator"] == OPERATOR_LABEL, "operator_label_mismatch",
                  "the operator is not the bound label")
    return {"accepted": True, "operator": OPERATOR_LABEL}


def _verify_window(_name: str, context: Mapping[str, str]) -> dict:
    """pi_window: this fit is planned for the witness window; the window is one span within 08:00-22:00 Kyiv on one
    Kyiv date; the container UTC clock is inside it."""
    w = pi_witness(context)
    planned = WINDOW_PLAN.get(w["window"])
    refuse_unless(planned is not None and (w["run_id"], w["fit"]) in planned, "pi_window_plan",
                  "this fit is not planned for the witness window")
    start, end = _parse_utc(w["start_utc"], "pi_window_invalid"), _parse_utc(w["end_utc"], "pi_window_invalid")
    (start_day, start_s), (end_day, end_s) = _kyiv_day_seconds(start), _kyiv_day_seconds(end)
    refuse_unless(start < end and start_day == end_day and start_s >= KYIV_OPEN_S and end_s <= KYIV_CLOSE_S,
                  "pi_window_invalid", "the window is not one span within 08:00-22:00 Kyiv")
    now = _utc_now()
    refuse_unless(start <= now <= end, "pi_window_closed", "the container clock is outside the PI's window")
    return {"accepted": True, "window": w["window"], "start_utc": w["start_utc"], "end_utc": w["end_utc"],
            "checked_utc": now.strftime(_UTC_FORMAT)}


def _verify_hg16(_name: str, context: Mapping[str, str]) -> dict:
    """hg16: the PI's dashboard credit figure, read at most 2 h before this fit's start (Q35 = A). The unchanged
    reservation guard then decides whether the credits suffice for this fit (project_guard)."""
    w = pi_witness(context)
    refuse_unless(_money(w["hg16_usd"]), "hg16_invalid", "the PI credit figure is not a decimal string")
    read, now = _parse_utc(w["hg16_read_utc"], "hg16_invalid"), _utc_now()
    refuse_unless(read <= now, "hg16_invalid", "the PI credit read lies in the future")
    refuse_unless((now - read).total_seconds() <= HG16_MAX_AGE_S, "hg16_stale",
                  "the PI credit read is more than 2 h old")
    return {"accepted": True, "credits_remaining_usd": w["hg16_usd"], "read_utc": w["hg16_read_utc"]}


def _verify_credential(_name: str, context: Mapping[str, str]) -> dict:
    """credential: an attestation that the token method V2 hands the token over; nothing here reads the token."""
    refuse_unless(pi_witness(context)["credential"] == CREDENTIAL_METHOD, "credential_method_invalid",
                  "the credential attestation is not the token method V2")
    return {"accepted": True, "credential": CREDENTIAL_METHOD}


def _verify_first_use(_name: str, context: Mapping[str, str]) -> dict:
    """first_use: the PI FINAL-A (a requests/ PI FINAL path) that records this window's first-use approval."""
    w = pi_witness(context)
    refuse_unless(_PI_FINAL_PATH.fullmatch(w["first_use"]) is not None, "first_use_invalid",
                  "the first-use approval is not a PI FINAL path")
    return {"accepted": True, "first_use": w["first_use"], "window": w["window"]}


def _verify_spend_launch_final(_name: str, context: Mapping[str, str]) -> dict:
    """spend_launch_final: FINAL 0706 by its sha256, and this fit's allowlist line."""
    w = pi_witness(context)
    refuse_unless(w["launch_spend_final_sha256"] == LAUNCH_SPEND_FINAL_SHA256, "spend_final_mismatch",
                  "the witness does not name the combined launch/spend FINAL 0706")
    line = FIT_ALLOWLIST.get((w["run_id"], w["fit"]))
    refuse_unless(isinstance(line, Mapping), "fit_not_allowlisted", "this fit has no spend line in FINAL 0706")
    return {"accepted": True, "final": LAUNCH_SPEND_FINAL, "final_sha256": LAUNCH_SPEND_FINAL_SHA256,
            "line": line["line"], "spend_usd": line["spend_usd"]}


def _verify_pi_close(_name: str, context: Mapping[str, str]) -> dict:
    """pi_close: the PI's dashboard read of this fit's own App: stopped, 0 running containers, its cost (at most
    US$2.50, else close ends the run as before), the read time and the PI FINAL-A that records it."""
    doc = _strict_json(context.get("pi_close_witness"), "pi_close_witness_missing", "pi_close_witness_invalid")
    refuse_unless(set(doc) == PI_CLOSE_WITNESS_KEYS and type(doc["v"]) is int and doc["v"] == 1
                  and type(doc["stopped"]) is bool and type(doc["running_containers"]) is int
                  and all(type(doc[k]) is str for k in ("run_id", "fit", "app_id", "pi_cost_usd", "read_utc",
                                                         "origin")),
                  "pi_close_witness_invalid", "the PI close witness keys or types are not the A1b schema")
    refuse_unless(doc["run_id"] == context.get("run_id") and doc["fit"] == context.get("fit")
                  and doc["app_id"] == context.get("app_id"), "pi_close_witness_mismatch",
                  "the PI close witness names another run, fit or App")
    refuse_unless(doc["stopped"] is True and doc["running_containers"] == 0, "pi_close_not_stopped",
                  "the PI did not read the App as stopped with 0 running containers")
    refuse_unless(_money(doc["pi_cost_usd"]), "pi_close_witness_invalid", "the PI cost is not a decimal string")
    read = _parse_utc(doc["read_utc"], "pi_close_witness_invalid")
    refuse_unless(read <= _utc_now(), "pi_close_witness_invalid", "the PI cost read lies in the future")
    # A1b FIX1 (reviewer 2 LOW 1): the PI's read is a post-stop read: not before the fit's own stop record.
    stop = _parse_utc(context.get("stop_utc"), "close_stop_utc_invalid")
    refuse_unless(read >= stop, "pi_close_read_before_stop", "the PI cost read precedes the fit's stop record")
    refuse_unless(_PI_FINAL_PATH.fullmatch(doc["origin"]) is not None, "pi_close_witness_invalid",
                  "the close witness origin is not a PI FINAL path")
    return {"accepted": True, "stopped": True, "running_containers": 0, "app_id": doc["app_id"],
            "pi_cost_usd": doc["pi_cost_usd"], "origin": doc["origin"], "read_utc": doc["read_utc"]}


def _bound(name: str, verify: Callable[[str, Mapping[str, str]], Any]) -> GateBinding:
    return GateBinding(f"A1b {name}: {A1B_FINALS}; the per-fit PI witness is pinned by the runner V10 authority "
                       "line", verify)


GATE_BINDINGS: Mapping[str, GateBinding | None] = MappingProxyType({
    "operator_a": _bound("operator_a", _verify_operator),
    "pi_window": _bound("pi_window", _verify_window),
    "hg16": _bound("hg16", _verify_hg16),
    "credential": _bound("credential", _verify_credential),
    "first_use": _bound("first_use", _verify_first_use),
    "spend_launch_final": _bound("spend_launch_final", _verify_spend_launch_final),
})
PI_CLOSE_BINDING: GateBinding | None = _bound("pi_close", _verify_pi_close)   # A1b (h)


# ---- (A1b FIX1, Codex HIGH 1; FIX2) the launch deadlines, re-checked after admission ----
# The binding rule (integrator ruling, requests/20261113-072000Z): no provider launch effect (the run-context
# entry, app.run, the first provider contact; or the spawn) after the window end minus HARD_BUDGET_S, and none
# while the PI's HG-16 read is more than 2 h old. "The fit's start" (FINAL 0832 Q35) is the client's launch request.
# 341 s is a PLANNING MARGIN, not a guarantee: it is the sum of the bounded SDK waits plus a record allowance, so
# that a normal fit ends inside the window. The steps after the spawn (collect, context exit, stop and records)
# always run to completion or to their existing held/unconfirmed disposition, even past the window end; they are
# never cut off or skipped for the window: stopping wins over the window. A stall in local record I/O can carry the
# final record past the window end (the PI is told in the readiness notice). The checks run before the ledger
# reservation (a typed refusal, no effect), before open_app and before the entry (no launch; the reservation stays
# a held liability) and before the spawn (no spawn; the App is stopped by the existing path); FIX2 repeats the
# open_app, entry and spawn checks inside each bounded worker, immediately before its SDK call (``_gated``).
def launch_deadlines(witnesses: Mapping[str, Mapping]) -> tuple[datetime, datetime]:
    """(window_by, hg16_by): the window end minus HARD_BUDGET_S, and the HG-16 read time plus 2 h, both from the
    accepted pi_window and hg16 witnesses. A missing or malformed time refuses launch_deadline_missing."""
    window, hg16 = witnesses.get("pi_window"), witnesses.get("hg16")
    end = _parse_utc(window.get("end_utc") if isinstance(window, Mapping) else None, "launch_deadline_missing")
    read = _parse_utc(hg16.get("read_utc") if isinstance(hg16, Mapping) else None, "launch_deadline_missing")
    return end - timedelta(seconds=HARD_BUDGET_S), read + timedelta(seconds=HG16_MAX_AGE_S)


def launch_deadline_missed(deadlines: tuple[datetime, datetime] | None) -> str | None:
    """The reason when the container clock is past a launch deadline (the HG-16 one first), else None."""
    if deadlines is None:   # only Bindings.launch_deadlines False (the offline fake-gate controls)
        return None
    window_by, hg16_by = deadlines
    now = _utc_now()
    if now > hg16_by:
        return "launch_deadline_hg16"
    if now > window_by:
        return "launch_deadline_window"
    return None


class _LaunchDeadline(Exception):
    """A launch deadline passed inside the launch body: before the entry or the spawn, or (FIX2) inside the
    open_app, entry or spawn worker before its SDK call."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def _check_launch(deadlines: tuple[datetime, datetime] | None) -> None:
    missed = launch_deadline_missed(deadlines)
    if missed is not None:
        raise _LaunchDeadline(missed)


def _gated(deadlines: tuple[datetime, datetime] | None, fn: Callable[[], Any]) -> Callable[[], Any]:
    """A1b FIX2 (Codex fix-check 1 finding 1): the callable a bounded worker runs. It rechecks the PI deadlines
    inside the worker, immediately before the SDK call, so a worker scheduled after a deadline never reaches the SDK.
    ``bounded.call_within`` hands the worker's _LaunchDeadline to the caller unchanged (its ``error`` re-raise)."""
    def run() -> Any:
        _check_launch(deadlines)
        return fn()
    return run


WITNESS_OPTIONS = ("--pi-witness", "--pi-close-witness")


def check_witness_argv(argv: list[str]) -> None:
    """A1b FIX1 (reviewer 2 N1): each witness option appears at most once, and only as the full token followed by
    its value: a repeat refuses pi_witness_repeated; an abbreviation (argparse would accept ``--pi-w``) or the
    ``--option=VALUE`` form refuses pi_witness_spelling. So FINAL-B's match sees exactly the witness that runs."""
    for option in WITNESS_OPTIONS:
        refuse_unless(argv.count(option) <= 1, "pi_witness_repeated", f"{option} is given more than once")
    for token in argv:
        head = token.split("=", 1)[0]
        if token in WITNESS_OPTIONS or not head.startswith("--") or len(head) <= 2:
            continue
        refuse_unless(not any(option.startswith(head) for option in WITNESS_OPTIONS), "pi_witness_spelling",
                      "a witness option is abbreviated or given in the --option=VALUE form")


class SdkAdapter(Protocol):
    """The ONE seam to the SDK. ``sdk_modal.ModalAdapter`` is the real one; controls use a fake."""

    def version(self) -> Any: ...

    def open_app(self, *, app_name: str, environment: str, image_id: str, options: Mapping[str, Any],
                 function: Callable[..., bytes]) -> Any: ...

    def collect(self, call_id: str, *, timeout_s: float, blob_limit: int) -> Any: ...

    def stop(self, app_id: str, *, timeout_s: float) -> None: ...


# ---- pins and the payload (a) ----

def verify_pins(src_root: Path = SRC_ROOT) -> None:
    for rel, sha in REUSED_PINS.items():
        try:
            ok = hashlib.sha256((src_root / rel).read_bytes()).hexdigest() == sha
        except OSError:
            ok = False
        refuse_unless(ok, "pin_mismatch", "a reused module is not the pinned LAYOUT file")


def read_payload(path: Path) -> bytes:
    try:
        st = os.lstat(path)
        raw = path.read_bytes() if stat.S_ISREG(st.st_mode) and st.st_size == PAYLOAD_SIZE else b""
    except OSError:
        raw = b""
    refuse_unless(len(raw) == PAYLOAD_SIZE and sha256_hex(raw) == PAYLOAD_SHA256, "transfer_set_mismatch",
                  "the payload bytes are not the reviewed file")
    return raw


def alias_module(path: Path, raw: bytes) -> types.ModuleType:
    """The verified bytes as the standalone FILE-mode module (child alias_module and check_f2, lines 149-171)."""
    refuse_unless(len(raw) == PAYLOAD_SIZE and sha256_hex(raw) == PAYLOAD_SHA256, "transfer_set_mismatch",
                  "the payload bytes are not the reviewed file")
    spec = importlib.util.spec_from_file_location(PAYLOAD_MODULE, str(path))
    module = importlib.util.module_from_spec(spec)
    module.__package__ = ""
    sys.modules[PAYLOAD_MODULE] = module
    exec(compile(raw, str(path), "exec"), module.__dict__)  # noqa: S102 -- executes the exact reviewed, hashed payload bytes only
    refuse_unless(type(module) is types.ModuleType and module.__name__ == PAYLOAD_MODULE
                  and module.__package__ in ("", None) and module.__file__ == str(path)
                  and sys.modules.get(PAYLOAD_MODULE) is module
                  and type(getattr(module, "rehearse_fit", None)) is types.FunctionType
                  and module.rehearse_fit.__module__ == PAYLOAD_MODULE
                  and module.rehearse_fit.__name__ == app_spec.FUNCTION_NAME, "f2_mode_invalid",
                  "the payload is not the standalone FILE-mode module")
    return module


def function_options() -> dict:
    """(b) A's FUNCTION_SPEC minus the name, plus F2's FILE selection; the adapter adds the image."""
    app_spec.check_function_spec(app_spec.FUNCTION_SPEC)
    options = {key: value for key, value in app_spec.FUNCTION_SPEC.items() if key != "name"}
    return {**options, "serialized": False, "include_source": True}


def payload_bytes(run_id: str, fit: str) -> bytes:
    """The verifier's expectation (rehearsal_minimal.payload_bytes, lines 924-930)."""
    check_run_fit(run_id, fit)
    seed = f"{run_id}/{fit}".encode()
    return b"".join(hashlib.sha256(seed + i.to_bytes(8, "big")).digest() for i in range(PAYLOAD_BYTES // 32))


def verify_payload(frame_raw: Any, *, run_id: str, fit: str) -> dict:
    """rehearsal_minimal.verify_payload (lines 957-965) with the F verifier. Commit 6: the delivering marker must be
    P's /2 marker (else ``marker_schema``); its worker-reported ``worker_sdk_version`` is returned."""
    verified = frame.verify_frame(frame_raw, f_cap=F_CAP, run_id=run_id, fit=fit)
    marker = verified.header["marker"]
    refuse_unless(marker["schema"] == frame.MARKER_SCHEMA_V2, "marker_schema",
                  "the delivering marker does not report the worker SDK version")
    sdk = marker["worker_sdk_version"]
    if verified.kind == "refusal":
        return {"status": "invalid", "payload_sha256": None, "reason": verified.reason, "worker_sdk_version": sdk}
    expected = payload_bytes(run_id, fit)
    refuse_unless(verified.weights == expected, "payload_invalid", "the payload is not this fit's synthetic bytes")
    return {"status": "valid", "payload_sha256": sha256_hex(expected), "reason": None, "worker_sdk_version": sdk}


def check_blob_plan(blob_limit: Any) -> None:
    """(f) rehearsal_minimal.payload_plan's limit checks (lines 940-946) with the declared S5 value."""
    refuse_unless(blob_limit is not None, "blob_limit_unknown", "no declared blob-output limit")
    refuse_unless(type(blob_limit) is int and blob_limit > 0, "term_invalid", "the limit is not a positive integer")
    refuse_unless(FRAME_MAX <= blob_limit, "blob_limit_exceeded", "the largest frame exceeds the declared limit")
    refuse_unless(0 < F_CAP <= F_CAP_MAX, "frame_cap_invalid", "f_cap is outside the per-fit envelope")


# ---- (i) the strict ledger reader and the reservation (rehearsal_minimal lines 145-343, without the chain) ----

def _money(value: Any) -> bool:
    return type(value) is str and _MONEY.fullmatch(value) is not None


def _csv_records(text: str) -> list[list[str]]:
    records: list[list[str]] = []
    fields: list[str] = []
    i, n = 0, len(text)
    while i < n:
        if text[i] == '"':
            i += 1
            parts = []
            while True:
                j = text.find('"', i)
                refuse_unless(j >= 0, "ledger_invalid", "a quoted field is not closed")
                parts.append(text[i:j])
                if text.startswith('""', j):
                    parts.append('"')
                    i = j + 2
                    continue
                i = j + 1
                break
            refuse_unless(i < n and text[i] in ",\n", "ledger_invalid",
                          "a closing quote is not followed by a comma or LF")
            value, quoted = "".join(parts), True
        else:
            j = i
            while text[j] not in ",\n":
                j += 1
            value, quoted = text[i:j], False
            refuse_unless('"' not in value and "\r" not in value, "ledger_invalid",
                          "an unquoted field holds a quote or a CR")
            i = j
        fields.append(value)
        if text[i] == ",":
            i += 1
            continue
        refuse_unless(quoted or fields != [""], "ledger_invalid", "the ledger holds a blank logical row")
        records.append(fields)
        fields = []
        i += 1
    return records


def strict_ledger(raw: Any) -> tuple[dict[str, str], ...]:
    refuse_unless(type(raw) is bytes and raw, "ledger_invalid", "the ledger is not non-empty bytes")
    refuse_unless(len(raw) <= LEDGER_INPUT_MAX, "ledger_too_large", "the ledger exceeds the 1 MiB input cap")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise RehearsalRefusal("ledger_invalid", "the ledger is not UTF-8") from None
    refuse_unless(not text.startswith("\ufeff") and "\x00" not in text, "ledger_invalid",
                  "the ledger has a BOM or a NUL")
    refuse_unless(text.endswith("\n"), "ledger_invalid", "the ledger's last row is not complete")
    header, *body = _csv_records(text)
    refuse_unless(tuple(header) == COLUMNS, "ledger_header", "the ledger header is not the Modal ledger header")
    rows: list[dict[str, str]] = []
    submitted: set[str] = set()
    reconciled: set[str] = set()
    for values in body:
        refuse_unless(len(values) == len(COLUMNS), "ledger_row_width", "a row is not the header's width")
        row = dict(zip(COLUMNS, values, strict=True))
        action, wave_id = row["action"], row["wave_id"]
        refuse_unless(action in ACTIONS, "ledger_action", "a row has an unknown action")
        refuse_unless(all(row[name] == "" or _money(row[name]) for name in MONEY_FIELDS), "ledger_money",
                      "a money cell is not a nonnegative finite decimal")
        if action == "wave_submitted":
            refuse_unless(wave_id != "" and _money(row["projected_usd"]), "ledger_money",
                          "a submission has no wave ID or no projected amount")
            refuse_unless(wave_id not in submitted, "ledger_duplicate_wave", "a wave ID is submitted twice")
            submitted.add(wave_id)
        elif action == "wave_reconciled":
            refuse_unless(wave_id in submitted and wave_id not in reconciled and _money(row["actual_usd"]),
                          "ledger_reconcile_unbound", "a reconciliation is unbound, repeated or lacks its amount")
            reconciled.add(wave_id)
        elif action == "charge":
            refuse_unless(_money(row["actual_usd"]), "ledger_money", "a charge has no actual amount")
        rows.append(row)
    return tuple(rows)


def append_continuity(before: bytes, after: bytes, row: bytes) -> dict:
    rows_before = strict_ledger(before)
    rows_after = strict_ledger(after)
    refuse_unless(type(row) is bytes and row.endswith(b"\n"), "ledger_continuity", "the row is not one complete row")
    single = strict_ledger(HEADER_LINE + row)
    refuse_unless(len(single) == 1, "ledger_continuity", "the appended bytes are not exactly one row")
    refuse_unless(after == before + row, "ledger_continuity", "the ledger is not the prefix plus the one row")
    refuse_unless(len(rows_after) == len(rows_before) + 1 and rows_after[-1] == single[0], "ledger_continuity",
                  "the re-read ledger does not end with exactly the one row")
    return {"before_sha256": sha256_hex(before), "after_sha256": sha256_hex(after), "row_sha256": sha256_hex(row)}


def check_profile(cfg: Any) -> None:
    try:
        rates, policy = cfg["rates_snapshot"], cfg["budget"]
        seen = {
            "rates_date": rates["date"], "gpu_usd_per_hour": rates["gpu_usd_per_hour"][GPU],
            "cpu_usd_per_core_hour": rates["cpu_usd_per_core_hour"],
            "memory_usd_per_gib_hour": rates["memory_usd_per_gib_hour"], "cap_usd": policy["cap_usd"],
            "safety_factor": policy["safety_factor"], "storage_reserve_usd": policy["storage_reserve_usd"],
            "credits_only": policy["credits_only"],
        }
    except (KeyError, TypeError):
        raise RehearsalRefusal("config_profile", "the configuration lacks the pinned fields") from None
    refuse_unless(all(type(seen[k]) is type(v) and seen[k] == v for k, v in PINNED_PROFILE.items()),
                  "config_profile", "the configuration is not the pinned rate and budget profile")


def pinned_config(cloud_raw: bytes) -> Mapping[str, Any]:
    """The frozen configs/v4/cloud.yaml from its exact reviewed bytes (rehearsal_minimal.pinned_config)."""
    refuse_unless(type(cloud_raw) is bytes and sha256_hex(cloud_raw) == CLOUD_CONFIG_SHA256, "cloud_config_unbound",
                  "the cloud configuration is not the reviewed frozen snapshot")
    try:
        import yaml  # PyYAML, as rehearsal_minimal line 270; imported only here
    except ImportError:
        raise RehearsalRefusal("config_parser_missing", "PyYAML is not importable") from None
    cfg = yaml.safe_load(cloud_raw.decode("utf-8"))
    check_profile(cfg)
    return cfg


def reservation_wave(run_id: str, fit: str) -> budget.WaveSpec:
    check_run_fit(run_id, fit)
    return budget.WaveSpec(wave_id=f"{WAVE_PREFIX}-{run_id}-{fit}", stage=STAGE, n_fits=1,
                           est_hours_per_fit=RESERVATION_HOURS, gpu=GPU, cpu_cores=CPU_CORES, memory_gib=MEMORY_GIB,
                           fixed_usd=RESERVATION_FIXED_USD)


def reservation(cfg: Mapping[str, Any], rows: tuple, *, run_id: str, fit: str, credits_remaining_usd: Any,
                utc: str) -> tuple[dict, bytes]:
    """rehearsal_minimal.reserve (lines 307-343) on an already strict-read snapshot: the unchanged guard (cap, US$10
    reserve, x1.5, the PI's credits less every unreconciled submission); the unrounded projection >= US$2.50 AND the
    formatted ledger amount exactly 2.5000. Nothing is written here."""
    check_profile(cfg)
    wave = reservation_wave(run_id, fit)
    refuse_unless(not any(row["wave_id"] == wave.wave_id for row in rows), "fit_consumed",
                  "the ledger already names this fit's wave")
    refuse_unless(_money(credits_remaining_usd), "credits_invalid", "the PI credit figure is not a decimal string")
    refuse_unless(type(utc) is str and _UTC.fullmatch(utc) is not None, "row_invalid", "the row time is not UTC")
    credits = float(credits_remaining_usd)
    projected = budget.project_wave(wave, budget.Rates.from_config(cfg))
    refuse_unless(type(projected) is float and math.isfinite(projected) and Decimal(projected) >= FIT_USD_CAP,
                  "reservation_short", "the unrounded projection is below the full US$2.50")
    try:
        projection = budget.approve_rows(wave, rows, cfg, credits)
    except budget.BudgetExceeded:
        raise RehearsalRefusal("project_guard", "the unchanged project guard refuses this reservation") from None
    refuse_unless(projection.projected_usd == projected, "reservation_short", "the guard priced another amount")
    try:
        row = budget.submission_row(wave, projection, rows, run_id=run_id, client=CLIENT_LABEL, note=NOTE)
    except (budget.BudgetExceeded, budget.LedgerError):
        raise RehearsalRefusal("fit_consumed", "the wave cannot be submitted on this snapshot") from None
    refuse_unless(row["projected_usd"] == RESERVATION_TEXT, "reservation_format",
                  "the formatted ledger amount is not exactly 2.5000")
    row = {**row, "utc": utc}
    row_bytes = budget.format_ledger_rows([row], COLUMNS, ACTIONS).encode("utf-8")
    parsed = strict_ledger(HEADER_LINE + row_bytes)
    refuse_unless(len(parsed) == 1 and parsed[0]["wave_id"] == wave.wave_id
                  and parsed[0]["projected_usd"] == RESERVATION_TEXT, "row_invalid",
                  "the formatted row does not read back as the one reservation row")
    return row, row_bytes


# ---- the fit record chain ----

def _read_bounded(path: Path, limit: int) -> bytes:
    try:
        st = os.lstat(path)
        raw = path.read_bytes() if stat.S_ISREG(st.st_mode) and st.st_size <= limit else None
    except OSError:
        raw = None
    refuse_unless(raw is not None, "input_invalid", "an input is missing or not a bounded regular file")
    return raw


def fit_dir(state_dir: Path, run_id: str, fit: str) -> Path:
    check_run_fit(run_id, fit)
    return Path(state_dir) / run_id / fit


def read_chain(fdir: Path, run_id: str, fit: str) -> list[dict]:
    """The fit's records in sequence order; a gap, a foreign or malformed record is damage and refuses."""
    if not fdir.is_dir():
        return []
    docs: list[dict] = []
    for p in sorted(fdir.iterdir()):
        try:
            doc = json.loads(_read_bounded(p, RECORD_INPUT_MAX).decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise RehearsalRefusal("record_chain_damaged", "a fit record is not JSON") from None
        refuse_unless(type(doc) is dict and doc.get("schema") == RECORD_SCHEMA and doc.get("run_id") == run_id
                      and doc.get("fit") == fit and doc.get("seq") == len(docs)
                      and p.name == f"{len(docs):02d}_{doc.get('phase')}.json",
                      "record_chain_damaged", "the fit records are not one exact chain")
        docs.append(doc)
    return docs


def stage_dir(fdir: Path) -> Path:
    """V7-1: the fit's stage folder (``<fit>.stage`` beside the fit folder); ``read_chain`` never reads it."""
    return fdir.with_name(fdir.name + STAGE_SUFFIX)


def _is_alias(path: Path, st: os.stat_result) -> bool:
    """V9-2: a symbolic link, a Windows junction or any other reparse point (never followed)."""
    return (stat.S_ISLNK(st.st_mode) or os.path.isjunction(path)
            or bool(getattr(st, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT))


def owned_stage(fdir: Path, stage: Path) -> Path:
    """V9-2: establishes the stage folder as a SEPARATE, owned namespace before a staged create, and re-checks it
    before the witness link. Both the fit folder and the stage folder must be real directories (no symbolic link,
    junction or reparse point, an existing path included) with different identities, so a staged create can never
    land in the chain. Any other state refuses ``stage_not_owned`` (typed); nothing is deleted or rewritten.
    Assumption (OPEN prerequisite, NOTES): the state folder's ancestors are trusted and this launcher is the sole
    writer, so the checked layout cannot be swapped between the check and the create or link."""
    try:
        with contextlib.suppress(FileExistsError):
            stage.mkdir()
        fst, sst = os.lstat(fdir), os.lstat(stage)
        same = os.path.samefile(stage, fdir)
    except OSError:
        raise RehearsalRefusal("stage_not_owned", "the fit or stage folder cannot be established or inspected") from None
    refuse_unless(stat.S_ISDIR(fst.st_mode) and stat.S_ISDIR(sst.st_mode)
                  and not _is_alias(fdir, fst) and not _is_alias(stage, sst)
                  and (sst.st_dev, sst.st_ino) != (fst.st_dev, fst.st_ino) and not same,
                  "stage_not_owned", "the stage folder is not a separate, real directory beside the fit folder")
    return stage


def append_record(fdir: Path, docs: list[dict], run_id: str, fit: str, phase: str, *,
                  on_synced: Callable[[int], Any] | None = None, stage: Path | None = None, **fields: Any) -> dict:
    """One durable, exclusive record; the chain in memory grows only after the bytes are synced.
    V6-1: ``on_synced(seq)`` is called only when ``os.fsync`` has positively returned, so a caller can tell a
    confirmed sync from bytes that are merely visible.
    V7-1, with ``stage``: the bytes are written, flushed and synced under the same name in the stage folder, and the
    chain name is created only afterwards by ONE exclusive hard link (``os.link`` never replaces an existing name).
    The chain name is therefore the positive witness that the sync returned; ``on_synced`` follows the link. Any
    failure or interrupt before the link returned leaves no chain name, only the staged bytes, never rewritten. The
    staged name is then removed best-effort; a leftover is outside the chain and changes nothing.
    V9-2: the stage folder is established and checked (``owned_stage``) before the staged create and checked again
    before the link; an alias or identity collision refuses ``stage_not_owned`` before either."""
    seq = len(docs)
    doc = {"schema": RECORD_SCHEMA, "run_id": run_id, "fit": fit, "seq": seq, "phase": phase,
           "utc": budget.utc_now(), **fields}
    raw = (json.dumps(doc, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    name = f"{seq:02d}_{phase}.json"
    if stage is not None:
        owned_stage(fdir, stage)
    with open((fdir if stage is None else stage) / name, "xb") as fh:
        fh.write(raw)
        fh.flush()
        os.fsync(fh.fileno())
        if on_synced is not None and stage is None:
            on_synced(seq)
    if stage is not None:
        owned_stage(fdir, stage)               # V9-2: the same separate namespace across the write/link boundary
        os.link(stage / name, fdir / name)   # the witness: exists only after the sync above returned
        if on_synced is not None:
            on_synced(seq)
        with contextlib.suppress(OSError):
            os.unlink(stage / name)
    docs.append(doc)
    return doc


# ---- gates and preconditions ----

def require_gates(gates: Mapping[str, GateBinding | None], context: Mapping[str, str]) -> dict[str, Mapping]:
    """Every PI gate, in a fixed order, before any effect: unbound -> gate_unbound; a verifier that does not return
    an accepted witness (or raises) -> gate_refused. The reason names the gate."""
    witnesses: dict[str, Mapping] = {}
    for name in PI_GATES:
        binding = gates.get(name)
        refuse_unless(type(binding) is GateBinding and callable(binding.verify) and binding.producer,
                      "gate_unbound", f"PI gate {name} is unbound")
        try:
            witness = binding.verify(name, MappingProxyType(dict(context)))
        except _FAULTS as exc:   # A1b: a verifier's typed refusal keeps its reason (RehearsalRefusal is an OSError)
            if isinstance(exc, RehearsalRefusal):
                raise
            witness = None
        refuse_unless(isinstance(witness, Mapping) and witness.get("accepted") is True, "gate_refused",
                      f"PI gate {name} did not accept this fit")
        witnesses[name] = witness
    return witnesses


STATE_TOP_FILES = (LEDGER_NAME, CLOUD_CONFIG_NAME, LEDGER_NAME + ".lock")   # A1 FIX1: the only top-level files


def _is_held(doc: Mapping[str, Any]) -> bool:
    """Phase held, or held=True: the definition ``close_fit`` uses (a stop_unknown record carries held=True)."""
    return doc.get("phase") == HELD or doc.get("held") is True


def _real_dir(path: Path) -> bool:
    """A1 FIX1: inspects ``path`` with lstat (an alias is never followed). False only when nothing exists there;
    True for a real directory. An existing alias (symbolic link, junction or reparse point, dangling or looping
    included), an existing non-directory or a stat failure refuses ``state_root_invalid``."""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return False
    except OSError:
        raise RehearsalRefusal("state_root_invalid", "a run, fit or stage root cannot be inspected") from None
    refuse_unless(stat.S_ISDIR(st.st_mode) and not _is_alias(path, st), "state_root_invalid",
                  "a run, fit or stage root is an alias or not a directory")
    return True


def _staged_docs(stage: Path, run_id: str, fit: str) -> list[dict]:
    """A1 FIX1: the records retained in a fit's stage folder (an unconfirmed link leaves its synced bytes there;
    a confirmed one leaves at most a best-effort leftover copy). Read-only: nothing is deleted, promoted or
    rewritten. A file that is not a bounded regular file of this fit's record schema refuses
    ``stage_record_damaged``; a folder that cannot be listed refuses ``held_scan_failed``."""
    try:
        names = sorted(stage.iterdir())
    except OSError:
        raise RehearsalRefusal("held_scan_failed", "a stage folder cannot be listed") from None
    docs: list[dict] = []
    for p in names:
        try:
            doc = json.loads(_read_bounded(p, RECORD_INPUT_MAX).decode("utf-8"))
        except (OSError, UnicodeDecodeError, ValueError):   # _read_bounded's refusal is an OSError too
            raise RehearsalRefusal("stage_record_damaged", "a staged record is not a readable record") from None
        refuse_unless(type(doc) is dict and doc.get("schema") == RECORD_SCHEMA and doc.get("run_id") == run_id
                      and doc.get("fit") == fit and type(doc.get("seq")) is int
                      and p.name == f"{doc['seq']:02d}_{doc.get('phase')}.json",
                      "stage_record_damaged", "a staged record is not this fit's record")
        docs.append(doc)
    return docs


def check_state_liabilities(state_dir: Path) -> None:
    """A1 (FIX1), read-only, before any effect. Every run folder in the state folder, both fits, chain and stage:
    - ``held_record_present``: a held record in any linked chain OR retained in any stage folder (Codex P1);
    - ``open_chain_present``: a non-empty linked chain whose last record is not CLOSED (a power cut, exit 23 or 25),
      in another run or in the other fit of the same run (integrator FIX1 item 3);
    - ``state_root_invalid``: an alias, non-directory or uninspectable run, fit or stage root, a top-level entry
      that is neither a real run folder nor one of STATE_TOP_FILES, or a run folder name outside the run-id grammar
      (Codex P2). A missing fit or stage folder is an empty chain;
    - ``record_chain_damaged`` (read_chain), ``stage_record_damaged`` and ``held_scan_failed`` (listing or reading).
    A held record takes precedence over an open chain."""
    try:
        entries = sorted(Path(state_dir).iterdir())
    except OSError:
        raise RehearsalRefusal("held_scan_failed", "the state folder cannot be listed") from None
    held = opened = False
    for entry in entries:
        try:
            st = os.lstat(entry)
        except OSError:
            raise RehearsalRefusal("state_root_invalid", "a state folder entry cannot be inspected") from None
        if stat.S_ISREG(st.st_mode) and not _is_alias(entry, st) and entry.name in STATE_TOP_FILES:
            continue
        refuse_unless(_real_dir(entry), "state_root_invalid", "a state folder entry vanished during the scan")
        try:
            check_run_fit(entry.name, FITS[0])
        except RehearsalRefusal:
            raise RehearsalRefusal("state_root_invalid", "a state folder entry is not a run folder") from None
        for fit in FITS:
            fdir = entry / fit
            if _real_dir(fdir):
                try:
                    docs = read_chain(fdir, entry.name, fit)
                except OSError as exc:   # RehearsalRefusal is an OSError: keep its own reason
                    if isinstance(exc, RehearsalRefusal):
                        raise
                    raise RehearsalRefusal("held_scan_failed", "a fit folder cannot be read") from None
                held = held or any(_is_held(d) for d in docs)
                opened = opened or (bool(docs) and docs[-1].get("phase") != CLOSED)
            stage = stage_dir(fdir)
            if _real_dir(stage):
                held = held or any(_is_held(d) for d in _staged_docs(stage, entry.name, fit))
    refuse_unless(not held, "held_record_present", "a held record exists in a run folder; " + PI_STOP_INSTRUCTION)
    refuse_unless(not opened, "open_chain_present",
                  "a run folder holds a fit chain that is not CLOSED (an interrupted or unrecorded fit)")


def check_fit_allowed(state_dir: Path, run_id: str, fit: str,
                      allowlist: Mapping[tuple[str, str], Mapping[str, Any]], measuring: bool) -> Mapping[str, Any]:
    """A1 (PI FINAL 20261113-0706 condition 1), before any effect: a hyphen-free run id; exactly one allowlisted
    (run_id, fit) pair, in its own mode, whose spend line equals FIT_USD_CAP; and no held record, open chain or
    invalid root in any run folder (``check_state_liabilities``, FIX1). Returns the pair's spend line. Each refusal
    has its own reason."""
    check_run_fit(run_id, fit)
    refuse_unless("-" not in run_id, "run_id_hyphenated",
                  "a run id with a hyphen could share another run's ceiling prefix")
    line = allowlist.get((run_id, fit))
    refuse_unless(isinstance(line, Mapping), "fit_not_allowlisted",
                  "this (run id, fit) pair is not one of the allowlisted fits of the launch/spend FINAL")
    refuse_unless(line.get("measuring") is measuring, "fit_mode_not_allowlisted",
                  "M1, M1R, M1R2, M1R3, M1R4 and M2 run only in the measuring mode; R1 and R2 never do")
    spend = line.get("spend_usd")
    refuse_unless(type(spend) is str and _MONEY.fullmatch(spend) is not None and Decimal(spend) == FIT_USD_CAP,
                  "spend_line_mismatch", "the pair's spend line is not the US$2.50 per-fit cap")
    check_state_liabilities(state_dir)
    return line


def precheck(state_dir: Path, run_id: str, fit: str, rows: tuple) -> None:
    """(d) Fit 1 has no predecessor. Fit 2 needs fit 1 CLOSED valid (not run-ended) and fit 1's single
    wave_submitted row of 2.5000 still present and unreconciled. Both fits stay within the US$5.00 ceiling."""
    if FITS.index(fit) == 1:
        first = FITS[0]
        # V8: the chain holds a CLOSED record only after its sync returned (staged witness, ``close_fit``); a staged
        # but unlinked CLOSED is outside the chain and admits nothing; damage refuses record_chain_damaged.
        docs = read_chain(fit_dir(state_dir, run_id, first), run_id, first)
        last = docs[-1] if docs else {}
        refuse_unless(last.get("phase") == CLOSED and last.get("result") == "valid" and last.get("run_ended") is False,
                      "fit1_not_closed_valid", "fit 2 needs fit 1 closed with a valid result")
        wave1 = f"{WAVE_PREFIX}-{run_id}-{first}"
        subs = [r for r in rows if r["action"] == "wave_submitted" and r["wave_id"] == wave1]
        refuse_unless(len(subs) == 1 and subs[0]["projected_usd"] == RESERVATION_TEXT
                      and not any(r["action"] == "wave_reconciled" and r["wave_id"] == wave1 for r in rows),
                      "fit1_reservation_missing", "fit 1's full reservation is not present and unreconciled")
    prefix = f"{WAVE_PREFIX}-{run_id}-"
    total = sum((Decimal(r["projected_usd"]) for r in rows
                 if r["action"] == "wave_submitted" and r["wave_id"].startswith(prefix)), Decimal(0))
    refuse_unless(total + Decimal(RESERVATION_TEXT) <= USD_CEILING, "usd_ceiling",
                  "this reservation would exceed the US$5.00 rehearsal ceiling")


# ---- (g) the bound stop ----

def stop_call(adapter: SdkAdapter, app_id: str, timeout_s: float, *, unresolved: list | None = None) -> bool:
    """STOP_CALL: one AppStop of exactly the trusted own App ID through the adapter, after the version, ID and
    timeout checks of the child prototype ``_stop_call`` (lines 585-623). Any fault is one typed stop_unknown.

    V3-1: an interrupt raised while the (local) SDK version is read is retained and the read is made once more, so
    the trusted own-App stop is still attempted. An interrupt raised inside the request leaves its outcome unknown
    (``stop_interrupted``): the request may have been sent, so it is never acknowledged and never sent again.
    V3-2: the request is waited for until an absolute deadline (timeout plus STOP_GRACE_S), then abandoned
    (``stop_unknown``). Returns True when an interrupt was retained.
    V4: the version read is bounded too (STOP_VERSION_S); an abandoned or late read or request is appended to
    ``unresolved`` (a live liability, V4-2)."""
    interrupted = False
    version = None
    for _read in range(2):
        try:
            version = bounded.call_within(adapter.version, deadline=time.monotonic() + STOP_VERSION_S,
                                          unresolved=unresolved, op="stop_version")
            break
        except KeyboardInterrupt:
            interrupted = True
        except _FAULTS:
            break
    reason = "stop_unknown"
    acknowledged = False
    if (type(version) is str and version == SDK_VERSION
            and type(app_id) is str and APP_ID.fullmatch(app_id) is not None
            and type(timeout_s) in (int, float) and 0 < timeout_s <= STOP_TIMEOUT_S):
        try:
            bounded.call_within(lambda: adapter.stop(app_id, timeout_s=float(timeout_s)),
                                deadline=time.monotonic() + float(timeout_s) + STOP_GRACE_S,
                                unresolved=unresolved, op="stop")
            acknowledged = True
        except KeyboardInterrupt:
            interrupted, reason = True, "stop_interrupted"
        except _FAULTS:
            acknowledged = False
    if acknowledged is not True:
        raise RehearsalRefusal(reason, "the own-App stop was not acknowledged; the outcome is unknown")
    return interrupted


STOP_CALL: Callable[..., bool] = stop_call   # BOUND (O10 closed), behind every gate


# ---- the fit ----

@dataclasses.dataclass
class _Fit:
    run_id: str
    fit: str
    fdir: Path
    docs: list
    app_id: str | None = None
    call_id: str | None = None
    interrupts: int = 0                  # V3-1: every interrupt observed (raised or deferred) before commitment
    context_exit: str = "not_entered"    # V3-2: entered, returned, timeout, fault
    unresolved: list = dataclasses.field(default_factory=list)  # V4-2: abandoned/late/faulted operations
    outcome: dict = dataclasses.field(default_factory=dict)     # V4-1: effects, committed, late_interrupts
    hold_after_commit: bool = False      # V4-1: keep Ctrl-C counted (never raised) after commitment (the CLI)
    recovery: str = "not_needed"         # V4-3: not_needed, found, none, unreadable

    def record(self, phase: str, **fields: Any) -> dict:
        """FINAL 1605: every held record (phase held, or held=True) carries the PI's stop instruction."""
        if phase == HELD or fields.get("held") is True:
            fields["pi_instruction"] = PI_STOP_INSTRUCTION
        return append_record(self.fdir, self.docs, self.run_id, self.fit, phase, **fields)

    def commit(self, disposition: int, late: int = 0) -> int:
        """V4-1: THE outcome commitment: from here on the disposition never changes; interrupts are late."""
        self.outcome["committed"] = disposition
        self.outcome["late_interrupts"] = self.outcome.get("late_interrupts", 0) + late
        return disposition


@contextlib.contextmanager
def _deferred_interrupts(f: _Fit):
    """V3-1/V3-3: Ctrl-C is counted, not raised, while a finite critical section runs (main thread only; elsewhere
    nothing can be deferred and the section's own handlers apply). V4-1: once the outcome is committed, a Ctrl-C is
    counted as LATE (outcome['late_interrupts']) and never changes it; with ``hold_after_commit`` (the CLI) the
    counting handler stays installed after the section, so no late signal can raise in the final handoff."""
    def count(_signum, _frame) -> None:
        if "committed" in f.outcome:
            f.outcome["late_interrupts"] = f.outcome.get("late_interrupts", 0) + 1
        else:
            f.interrupts += 1

    try:
        previous = signal.signal(signal.SIGINT, count)
        installed = True
    except ValueError:
        previous, installed = None, False
    try:
        yield
    finally:
        if installed and not ("committed" in f.outcome and f.hold_after_commit):
            signal.signal(signal.SIGINT, previous if previous is not None else signal.default_int_handler)


class _BoundedSession:
    """V3-2: the adapter's run context under absolute bounds: enter and spawn by the launch deadline; exit within its
    own allowance, whose timeout or fault is recorded in ``context_exit`` and never blocks the stop. A1b FIX2: the
    entry and spawn workers recheck the PI deadlines before their SDK call (``_gated``); the exit never does."""

    def __init__(self, inner: Any, f: _Fit, clock: Callable[[], float], launch_deadline: float,
                 pi_deadlines: tuple[datetime, datetime] | None = None):
        self._inner, self._f, self._clock, self._deadline = inner, f, clock, launch_deadline
        self._pi_deadlines = pi_deadlines

    def __enter__(self) -> Self:
        bounded.call_within(_gated(self._pi_deadlines, self._inner.__enter__), deadline=self._deadline,
                            clock=self._clock, unresolved=self._f.unresolved, op="enter")
        self._f.context_exit = "entered"
        return self

    def __exit__(self, *exc: object) -> Any:
        """V4-2: a timed-out (abandoned or late) or faulted exit is an unresolved liability, never a clean exit."""
        try:
            bounded.call_within(lambda: self._inner.__exit__(*exc), deadline=self._clock() + EXIT_ALLOWANCE_S,
                                clock=self._clock, unresolved=self._f.unresolved, op="exit")
            self._f.context_exit = "returned"
        except bounded.NotStarted:
            self._f.context_exit = "not_started"
            self._f.unresolved.append("exit:not_started")
        except (bounded.Abandoned, bounded.LateCompletion):
            self._f.context_exit = "timeout"   # call_within already recorded exit:abandoned or exit:late
        except TimeoutError:   # V6-2: the SDK's own exit raised a timeout: the exit did not complete
            self._f.context_exit = "timeout_raised"
            self._f.unresolved.append("exit:timeout_raised")
        except _FAULTS:
            self._f.context_exit = "fault"
            self._f.unresolved.append("exit:fault")
        except KeyboardInterrupt:   # V6-2: interrupted in the wait (abandoned, already recorded) or by the SDK
            self._f.context_exit = "interrupted"
            if "exit:abandoned" not in self._f.unresolved:
                self._f.unresolved.append("exit:interrupted")
            raise
        return False

    @property
    def app_id(self) -> Any:
        return getattr(self._inner, "app_id", None)

    def spawn(self, **kwargs: Any) -> Any:
        return bounded.call_within(_gated(self._pi_deadlines, lambda: self._inner.spawn(**kwargs)),
                                   deadline=self._deadline, clock=self._clock,
                                   unresolved=self._f.unresolved, op="spawn")


def _admit(state_dir: Path, run_id: str, fit: str, adapter: SdkAdapter, bindings: Bindings) -> tuple:
    """Every refusal before any effect. Returns (witnesses, payload path, raw, module)."""
    check_run_fit(run_id, fit)
    function_options()
    witnesses = require_gates(bindings.gates, {"run_id": run_id, "fit": fit,
                                               "wave_id": f"{WAVE_PREFIX}-{run_id}-{fit}",
                                               "pi_witness": bindings.pi_witness or ""})   # A1b
    check_image_id(bindings.image_id)
    refuse_unless(type(bindings.measure_worker_sdk) is bool, "measure_mode_invalid",
                  "the measuring mode must be exactly True or False")
    if bindings.fit_allowlist is not None:   # A1: bound in DEFAULT_BINDINGS (PI FINAL 20261113-0706)
        check_fit_allowed(state_dir, run_id, fit, bindings.fit_allowlist, bindings.measure_worker_sdk)
    if bindings.measure_worker_sdk:   # commit 6: measuring mode, only while the identity is OPEN
        refuse_unless(bindings.worker_sdk_identity is None, "worker_sdk_already_bound",
                      "the measuring mode runs only while no worker SDK identity is bound")
    else:
        refuse_unless(type(bindings.worker_sdk_identity) is str and bindings.worker_sdk_identity != "",
                      "worker_sdk_unbound", "no worker-image SDK identity is bound (S6 OPEN)")
        refuse_unless(frame.worker_sdk_version_ok(bindings.worker_sdk_identity), "worker_sdk_identity_invalid",
                      "the bound worker SDK identity is not a version of digits and dots")
    try:
        version = adapter.version()
    except _FAULTS:
        version = None
    refuse_unless(type(version) is str and version == SDK_VERSION, "sdk_version_mismatch",
                  "the client SDK is not the pinned 1.6.1")
    check_blob_plan(BLOB_LIMIT_BYTES)
    path = SRC_ROOT / PAYLOAD_REL
    raw = read_payload(path)
    module = alias_module(path, raw)
    refuse_unless(not fit_dir(state_dir, run_id, fit).exists(), "fit_consumed", "this fit already has records")
    return witnesses, path, raw, module


def _ledger_observation(ledger: Path, before: bytes) -> dict:
    """V3-3: a bounded, read-only look at the ledger after an append of unknown outcome (sizes and hashes only)."""
    try:
        after = _read_bounded(ledger, 2 * LEDGER_INPUT_MAX)
    except RehearsalRefusal:
        return {"state": "unreadable", "before_bytes": len(before)}
    if after == before:
        state = "unchanged"
    elif after.startswith(before):
        state = "bytes_appended"
    else:
        state = "changed_otherwise"
    return {"state": state, "before_bytes": len(before), "after_bytes": len(after),
            "before_sha256": sha256_hex(before), "after_sha256": sha256_hex(after)}


def _reserve(state_dir: Path, f: _Fit, witnesses: Mapping, bindings: Bindings,
             deadlines: tuple[datetime, datetime] | None = None) -> int | None:
    """The reservation under the ledger lock. None when reserved; otherwise EXIT_UNKNOWN (a held liability record)
    or EXIT_LIABILITY_UNRECORDED (no record could be written).

    A1b FIX1: the launch deadlines are re-checked under the lock, after the guard and immediately before the first
    effect; a passed deadline refuses typed (launch_deadline_hg16 or launch_deadline_window) with nothing written.

    V3-3: the append is ATTEMPTED just before budget.append_ledger is called and RETURNED only when that returns.
    A fault before the attempt changed nothing and refuses. After the attempt, a fault or interrupt (in the write,
    flush, fsync, re-read or lock release) never assumes that no bytes changed: a held record keeps the liability,
    with a bounded ledger observation. Ctrl-C is deferred across the whole section. Nothing is appended again,
    reconciled, rolled back or released; the budget helpers are unchanged."""
    ledger = Path(state_dir) / LEDGER_NAME
    cfg = bindings.config_loader(_read_bounded(Path(state_dir) / CLOUD_CONFIG_NAME, CONFIG_INPUT_MAX))
    credits = witnesses["hg16"].get("credits_remaining_usd")
    attempted, returned, continuity, held, before = False, False, None, None, b""
    with _deferred_interrupts(f):
        try:
            with budget.ledger_lock(ledger, timeout_s=10.0):
                before = _read_bounded(ledger, LEDGER_INPUT_MAX)
                rows = strict_ledger(before)
                precheck(state_dir, f.run_id, f.fit, rows)
                row, row_bytes = reservation(cfg, rows, run_id=f.run_id, fit=f.fit, credits_remaining_usd=credits,
                                             utc=budget.utc_now())
                missed = launch_deadline_missed(deadlines)   # A1b FIX1: the last check before the first effect
                if missed is not None:
                    raise RehearsalRefusal(missed, "a launch deadline passed before the reservation; nothing written")
                f.outcome["effects"] = True   # V4-1: from here on the CLI never reports a pre-effect outcome
                attempted = True
                budget.append_ledger(ledger, [row], COLUMNS, ACTIONS)
                returned = True
                try:
                    continuity = append_continuity(before, _read_bounded(ledger, LEDGER_INPUT_MAX + len(row_bytes)),
                                                   row_bytes)
                except RehearsalRefusal as exc:
                    held = exc.reason
        except (*_FAULTS, budget.LedgerError, KeyboardInterrupt) as exc:
            if not attempted:  # nothing was written: a refusal (or the fault itself) as before
                if isinstance(exc, (budget.LedgerError, OSError)) and not isinstance(exc, RehearsalRefusal):
                    raise RehearsalRefusal("ledger_refused", "the ledger could not be locked or read") from None
                raise
            if isinstance(exc, KeyboardInterrupt):
                f.interrupts += 1
            held = "append_outcome_unknown" if not returned else (held or "ledger_error_after_append")
        liability = ("reservation_appended_unverified" if returned else "reservation_append_outcome_unknown")
        observed = _ledger_observation(ledger, before) if attempted and not returned else None
        try:
            f.fdir.mkdir(parents=True)
            if held is not None:
                f.record(HELD, reason=held, liability=liability, append="returned" if returned else "attempted",
                         ledger_observed=observed)
                return f.commit(EXIT_UNKNOWN)
            f.record(RESERVED, wave_id=f"{WAVE_PREFIX}-{f.run_id}-{f.fit}", reserved_usd=RESERVATION_TEXT,
                     ledger=continuity)
        except (OSError, KeyboardInterrupt):
            state = (observed or {}).get("state", "appended" if returned else "unknown")
            print(f"launcher reservation liability NOT recorded: wave_id {WAVE_PREFIX}-{f.run_id}-{f.fit} "
                  f"append {'returned' if returned else 'attempted'} ledger {state}; the reservation may exist; "
                  f"never re-run this fit; the PI reconciles by hand. {PI_STOP_INSTRUCTION}", file=sys.stderr)
            return f.commit(EXIT_LIABILITY_UNRECORDED)
    return None


def _trusted_app_id(value: Any) -> bool:
    return type(value) is str and APP_ID.fullmatch(value) is not None


# M1 call-id FIX2 (requests/20261114-084700Z): the only type tags call_id_shape writes. A type is matched by identity
# (``is``) in this tuple: no hash, equality, attribute or name lookup on it, so a metaclass can run no code here.
_SHAPE_TYPES = ((str, "str"), (type(None), "NoneType"), (bool, "bool"), (int, "int"), (float, "float"),
                (bytes, "bytes"), (bytearray, "bytearray"), (list, "list"), (tuple, "tuple"), (dict, "dict"))


def call_id_shape(value: Any) -> dict:
    """M1 call-id fix: what the held ``call_id_untrusted`` record says about the untrusted value, never the value,
    a substring or a hash of it: its type tag, its length (a str only, else None), whether it starts with "fc-",
    and the sorted classes of its characters (upper, lower, digit, underscore, hyphen, other; ASCII letters and
    digits only, so any non-ASCII character is "other").

    FIX2 (requests/20261114-084700Z): the type tag is the _SHAPE_TYPES name of the exact built-in type, else "other"
    (a str subclass too). ``type(value)`` reads the object's type slot and runs no user code; for a value whose type
    is not exactly str nothing else is touched (no __name__, repr, str, len, startswith or iteration)."""
    t = type(value)
    if t is not str:
        tag = next((name for known, name in _SHAPE_TYPES if t is known), "other")
        return {"type": tag, "length": None, "fc_prefix": False, "classes": []}
    classes = set()
    for ch in value:
        if "A" <= ch <= "Z":
            classes.add("upper")
        elif "a" <= ch <= "z":
            classes.add("lower")
        elif "0" <= ch <= "9":
            classes.add("digit")
        elif ch == "_":
            classes.add("underscore")
        elif ch == "-":
            classes.add("hyphen")
        else:
            classes.add("other")
    return {"type": "str", "length": len(value), "fc_prefix": value.startswith("fc-"), "classes": sorted(classes)}


def run_fit(state_dir: Path, run_id: str, fit: str, *, adapter: SdkAdapter, bindings: Bindings,
            clock: Callable[[], float] = time.monotonic, outcome: dict | None = None,
            hold_after_commit: bool = False) -> int:
    """ONE fit. Refusals before any effect raise RehearsalRefusal (the CLI maps them to EXIT_REFUSED).

    V4-1: every return after the first effect is a COMMITTED disposition (``_Fit.commit``); ``outcome`` (the CLI's
    dict, when given) carries 'effects' and 'committed' out, so an interrupt that reaches the caller late cannot move
    the disposition. ``hold_after_commit`` keeps the counting Ctrl-C handler installed after commitment (the CLI).
    V4-2/V4-3: see ``_recover_app_id``, ``_commit_without_app_id`` and ``_stop_and_record``."""
    state_dir = Path(state_dir)
    witnesses, path, raw, module = _admit(state_dir, run_id, fit, adapter, bindings)
    # A1b FIX1: the deadlines come from the accepted witnesses (before any effect); False only in fake-gate controls
    deadlines = None if bindings.launch_deadlines is False else launch_deadlines(witnesses)
    f = _Fit(run_id, fit, fit_dir(state_dir, run_id, fit), [], outcome=outcome if outcome is not None else {},
             hold_after_commit=hold_after_commit)
    held = _reserve(state_dir, f, witnesses, bindings, deadlines)
    if held is not None:
        return held
    if f.interrupts:  # Ctrl-C during the reservation: the reservation is kept and nothing is launched
        with _deferred_interrupts(f):
            try:
                f.record(HELD, reason="interrupted_before_launch", liability="reservation_held_unlaunched")
            except (OSError, KeyboardInterrupt):
                print(f"launcher reservation kept, NOT recorded as unlaunched: wave_id {WAVE_PREFIX}-{run_id}-{fit}. "
                      f"{PI_STOP_INSTRUCTION}", file=sys.stderr)
                return f.commit(EXIT_LIABILITY_UNRECORDED)
            return f.commit(EXIT_INTERRUPTED)
    missed = launch_deadline_missed(deadlines)   # A1b FIX1: after the reservation, before open_app
    if missed is not None:
        return _hold_unlaunched(f, missed, "open_app")
    code = EXIT_UNKNOWN
    after = "normal"
    stage = "open_app"
    trouble: str | None = None
    unlaunched: str | None = None   # A1b FIX1: a launch deadline passed before the run-context entry
    session: _BoundedSession | None = None
    collect_deadline = 0.0
    try:
        try:
            launch_deadline = clock() + LAUNCH_WINDOW_S
            inner = bounded.call_within(   # A1b FIX2: the worker rechecks the PI deadlines (_gated)
                _gated(deadlines, lambda: adapter.open_app(app_name=APP_NAME, environment=ENVIRONMENT,
                                                           image_id=bindings.image_id, options=function_options(),
                                                           function=module.rehearse_fit)),
                deadline=launch_deadline, clock=clock, unresolved=f.unresolved, op="open_app")
            session = _BoundedSession(inner, f, clock, launch_deadline, deadlines)
            stage = "enter"
            _check_launch(deadlines)   # A1b FIX1: before the run-context entry (the first provider contact)
            with session:
                stage = "app_id"
                app_id = session.app_id
                if _trusted_app_id(app_id):
                    f.app_id = app_id
                    f.record(PENDING, app_id=app_id)
                    try:
                        same = read_payload(path) == raw
                    except RehearsalRefusal:
                        same = False
                    if not same:
                        f.record(CUSTODY, reason="payload_changed_no_spawn")
                        code = EXIT_CUSTODY
                    else:
                        stage = "spawn"
                        _check_launch(deadlines)   # A1b FIX1: no spawn after a deadline; the App is stopped
                        call_id = session.spawn(run_id=run_id, fit=fit, f_cap=F_CAP)
                        if type(call_id) is str and CALL_ID.fullmatch(call_id) is not None:
                            f.call_id = call_id
                            f.record(SPAWNED, app_id=app_id, call_id=call_id, f_cap=F_CAP)
                            collect_deadline = clock() + COLLECT_WINDOW_S
                        else:
                            f.record(HELD, reason="call_id_untrusted", call_id_shape=call_id_shape(call_id))
                else:
                    f.record(HELD, reason="app_id_untrusted", stop="impossible_without_trusted_app_id")
        except _LaunchDeadline as exc:   # A1b FIX1; FIX2: also raised inside the open_app/entry/spawn workers
            if f.app_id is None:   # at open_app or before the entry: nothing launched, nothing to stop
                unlaunched = exc.reason
            else:                  # before the spawn: no spawn; held, then the existing stop
                trouble = f"{exc.reason}_before_spawn"
        except bounded.NotStarted:
            trouble = f"launch_not_started_{stage}"
        except TimeoutError:
            trouble = f"launch_timeout_{stage}"
        except _FAULTS:
            trouble = "launch_body_unknown"
        if trouble is not None:
            with _deferred_interrupts(f):
                _recover_app_id(f, session, clock, trouble)
                if f.app_id is not None:
                    f.record(HELD, reason=trouble, unresolved=list(f.unresolved), recovery=f.recovery)
        elif f.call_id is not None:
            if f.unresolved:  # V4-2: an abandoned or late operation: no collect, no valid outcome
                f.record(HELD, reason="unresolved_before_collect", unresolved=list(f.unresolved))
            else:
                stage = "collect"
                code = _collect(f, adapter, clock, collect_deadline, bindings)
    except (*_FAULTS, KeyboardInterrupt) as exc:
        if isinstance(exc, KeyboardInterrupt):
            after, trouble = "interrupt", f"interrupted_at_{stage}"
            f.interrupts += 1
        else:
            after, trouble = "fault", trouble or f"fault_at_{stage}"
    finally:
        if after != "normal" and f.app_id is None:
            with _deferred_interrupts(f):
                _recover_app_id(f, session, clock, trouble or after)
        if unlaunched is not None and after == "normal" and f.app_id is None:
            code = _hold_unlaunched(f, unlaunched, stage)   # A1b FIX1/FIX2: open_app or enter; nothing to stop
        elif f.app_id is not None:
            code = _stop_and_record(f, adapter, code, after)
        else:
            code = _commit_without_app_id(f, code, trouble)
    return code


def _hold_unlaunched(f: _Fit, reason: str, at: str) -> int:
    """A1b FIX1: a launch deadline passed after the reservation and before the run-context entry. Nothing is
    launched; the reservation stays a held liability (as interrupted_before_launch), never released or rolled back.
    Exit 20 (EXIT_UNKNOWN, a held record; close refuses it and every later fit refuses held_record_present), or 25
    when the held record cannot be written."""
    with _deferred_interrupts(f):
        try:
            f.record(HELD, reason=reason, liability="reservation_held_unlaunched", at=at)
        except (OSError, KeyboardInterrupt):
            print(f"launcher reservation kept, NOT recorded as unlaunched ({reason}): wave_id "
                  f"{WAVE_PREFIX}-{f.run_id}-{f.fit}. {PI_STOP_INSTRUCTION}", file=sys.stderr)
            return f.commit(EXIT_LIABILITY_UNRECORDED)
        return f.commit(EXIT_UNKNOWN)


def _recover_app_id(f: _Fit, session: _BoundedSession | None, clock: Callable[[], float], reason: str) -> None:
    """V4-3: THE one bounded, read-only own-ID recovery, shared by the timeout, fault and interrupt paths (at most
    once per fit). It reads the session's App ID attribute within RECOVERY_S (no other SDK call), validates it, sets
    it as the trusted App ID (so the existing single stop-and-record runs) and persists it as a pending record."""
    if f.app_id is not None or f.recovery != "not_needed":
        return
    f.recovery = "none"
    if session is None:
        return
    try:
        app_id = bounded.call_within(lambda: session.app_id, deadline=clock() + RECOVERY_S, clock=clock,
                                     unresolved=f.unresolved, op="recover_app_id")
    except (*_FAULTS, KeyboardInterrupt):
        f.recovery = "unreadable"
        return
    if not _trusted_app_id(app_id):
        return
    f.app_id, f.recovery = app_id, "found"
    try:
        f.record(PENDING, app_id=app_id, launch=reason)
    except (OSError, KeyboardInterrupt):
        f.recovery = "found_unrecorded"   # the stop still runs; its own record carries the App ID


def _commit_without_app_id(f: _Fit, code: int, trouble: str | None) -> int:
    """No trusted App ID even after the shared recovery: an App, if one exists, cannot be stopped here. The held
    record says so and carries the PI's instruction (FINAL 1605); the disposition is committed at that record.
    V6-3: when the held record was written in the launch body (app_id_untrusted), any liability accumulated AFTER it
    (an unresolved entry or an unsuccessful context exit) is first persisted in a final held record."""
    with _deferred_interrupts(f):
        if trouble is None:   # app_id_untrusted: its held record was written in the launch body
            if not f.unresolved and f.context_exit == "returned":
                return f.commit(code)
            try:
                f.record(HELD, reason="liability_after_held", stop="impossible_without_trusted_app_id",
                         context_exit=f.context_exit, recovery=f.recovery, unresolved=list(f.unresolved),
                         interrupts=f.interrupts)
            except (OSError, KeyboardInterrupt):
                print(f"launcher liability after the held record NOT recorded: context_exit {f.context_exit} "
                      f"unresolved {len(f.unresolved)}. {PI_STOP_INSTRUCTION}", file=sys.stderr)
                return f.commit(EXIT_RECORD_FAILED)
            return f.commit(code)
        try:
            f.record(HELD, reason=trouble, stop="impossible_without_trusted_app_id", recovery=f.recovery,
                     unresolved=list(f.unresolved), interrupts=f.interrupts)
        except (OSError, KeyboardInterrupt):
            print(f"launcher {trouble} before a trusted App ID; NOT recorded. {PI_STOP_INSTRUCTION}", file=sys.stderr)
            return f.commit(EXIT_RECORD_FAILED)
        return f.commit(EXIT_UNKNOWN)


_BLOB_HOST = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)+")


def _observed_host(adapter: SdkAdapter) -> str | None:
    """V9.2 (PI FINAL 20261112-0930 Q19 = A): the adapter's observed BlobGet host name alone, re-checked against
    the same host grammar as sdk_modal; anything else (absent, a URL, a malformed name) is recorded as None."""
    host = getattr(adapter, "observed_host", None)
    return host if type(host) is str and _BLOB_HOST.fullmatch(host) is not None else None


# Step C (PI FINAL 20261115-1744 item 2): P's fixed PayloadRefusal codes (its _MESSAGES keys and its literal
# _require codes). A worker refusal's code token (sdk_modal keeps only that token) is recorded only if it is one of
# these; anything else is REFUSAL_UNRECOGNIZED. A control checks that this set equals P's codes exactly.
_P_ID_ROLES = ("task_id", "input_id", "call_id")
_P_ID_SHAPES = ("none", "long", "empty", "non_ascii", "first", "colon", "dot", "slash", "space", "other_ascii")
P_REFUSAL_CODES: frozenset[str] = frozenset({
    "frame_cap_nonpositive", "frame_cap_too_large", "run_invalid", "fit_invalid", "marker_invalid",
    "marker_identity", "header_too_large", "runtime_missing", "runtime_invalid", "runtime_changed",
    "clock_invalid", "entropy_invalid", "worker_sdk_invalid", "runtime_invalid_lifecycle",
    "runtime_invalid_concurrency", "runtime_invalid_current", "runtime_invalid_flags", "runtime_invalid_sole",
    "runtime_invalid_match", "runtime_invalid_retry", "runtime_invalid_callable",
    *(f"runtime_invalid_{role}_{shape}" for role in _P_ID_ROLES for shape in _P_ID_SHAPES),
})
REFUSAL_UNRECOGNIZED = "unrecognized"


def _observed_refusal(adapter: SdkAdapter) -> str:
    """Step C: the adapter's observed PayloadRefusal code token, recorded only if it is one of P's fixed codes;
    anything else (absent, not text, any other text) is recorded as REFUSAL_UNRECOGNIZED."""
    code = getattr(adapter, "observed_refusal", None)
    return code if type(code) is str and code in P_REFUSAL_CODES else REFUSAL_UNRECOGNIZED


def _collect(f: _Fit, adapter: SdkAdapter, clock: Callable[[], float], deadline: float, bindings: Bindings) -> int:
    """The collect window is absolute: COLLECT_WINDOW_S from the spawn, enforced by bounded.call_within (V3-2).
    V4-2/V4-4: an abandoned or late collect is a liability in ``f.unresolved``; a late result is never accepted.
    V9.2: every collect record carries ``blob_host``, the observed BlobGet host name alone (or None).
    Commit 6: the worker SDK identity check, after the verified frame. Measuring mode records the reported version
    with status ``measured`` and returns EXIT_MEASURED, never EXIT_VALID; otherwise a version other than the bound
    identity is collected ``invalid`` (``worker_sdk_mismatch``). Step C: a ``result_status`` collect failure (the
    worker's call failed) also carries ``refusal_code``, P's fixed code or ``unrecognized`` (``_observed_refusal``)."""
    def rec(phase: str, **fields: Any) -> dict:
        return f.record(phase, blob_host=_observed_host(adapter), **fields)

    remaining = deadline - clock()
    if remaining <= 0:
        rec(COLLECT_FAILED, reason="collect_expired")
        return EXIT_COLLECT_FAILED
    try:
        blob = bounded.call_within(
            lambda: adapter.collect(f.call_id, timeout_s=float(remaining), blob_limit=BLOB_LIMIT_BYTES),
            deadline=deadline, clock=clock, unresolved=f.unresolved, op="collect")
        refuse_unless(type(blob) is bytes, "collect_invalid", "the collected value is not bytes")
        refuse_unless(len(blob) <= BLOB_LIMIT_BYTES, "blob_over_limit", "the frame exceeds the declared blob limit")
        verified = verify_payload(blob, run_id=f.run_id, fit=f.fit)
    except bounded.NotStarted:
        rec(COLLECT_FAILED, reason="collect_expired")
        return EXIT_COLLECT_FAILED
    except bounded.LateCompletion:
        rec(COLLECT_FAILED, reason="collect_late")
        return EXIT_COLLECT_FAILED
    except TimeoutError:
        rec(COLLECT_FAILED, reason="collect_timeout")
        return EXIT_COLLECT_FAILED
    except RehearsalRefusal as exc:
        if exc.reason == "result_status":   # Step C: the worker's call failed; record its fixed code alone
            rec(COLLECT_FAILED, reason=exc.reason, refusal_code=_observed_refusal(adapter))
        else:
            rec(COLLECT_FAILED, reason=exc.reason)
        return EXIT_COLLECT_FAILED
    except _FAULTS:
        rec(COLLECT_FAILED, reason="collect_fault")
        return EXIT_COLLECT_FAILED
    sdk = verified["worker_sdk_version"]
    if bindings.measure_worker_sdk:
        rec(COLLECTED, status=MEASURED, payload_sha256=verified["payload_sha256"], reason=verified["reason"],
            worker_sdk_version=sdk)
        return EXIT_MEASURED
    if sdk != bindings.worker_sdk_identity:
        rec(COLLECTED, status="invalid", payload_sha256=verified["payload_sha256"], reason="worker_sdk_mismatch",
            worker_sdk_version=sdk)
        return EXIT_INVALID
    rec(COLLECTED, status=verified["status"], payload_sha256=verified["payload_sha256"], reason=verified["reason"],
        worker_sdk_version=sdk)
    return EXIT_VALID if verified["status"] == "valid" else EXIT_INVALID


def _stop_and_record(f: _Fit, adapter: SdkAdapter, code: int, after: str) -> int:
    """The stop attempt on every exit once an App ID is trusted; its outcome is always recorded.

    V3-1: the whole section runs with Ctrl-C deferred (counted, not raised). An interrupt that still surfaces as an
    exception is retained: before the request the stop is still attempted (stop_call), inside it the outcome is
    unknown, at the record boundary the outcome is unrecordable (exit 23, bounded diagnostic). The disposition is
    decided BEFORE the record, written into it and returned, so the record and the exit code agree; an interrupt
    after the record cannot change either.

    V4-1: the record is the outcome-commitment boundary. Interrupts counted while the record is written are LATE:
    the disposition already written stands and they are reported (``late_interrupts``). A write that raised is
    re-read once (``_record_landed``): a complete record commits its own disposition, otherwise exit 23.
    V4-2: any unresolved operation (abandoned, late or not started at exit) holds the fit: exit 20 at best, the
    record says held with the list, and close refuses it. FINAL 1605: a held record carries the PI's instruction.
    V6-1: the re-read applies ONLY after the record's sync positively completed (``on_synced``). A failed or
    interrupted sync is unconfirmed even if the bytes are visible: ``_record_unconfirmed`` (exit 23).
    V7-1: the stop record is staged; its chain name, the only thing close and fit 2 read, exists only after its sync
    returned (``append_record(stage=...)``)."""
    with _deferred_interrupts(f):
        try:
            if STOP_CALL(adapter, f.app_id, STOP_TIMEOUT_S, unresolved=f.unresolved):
                f.interrupts += 1
            phase, reason = STOP_REQUESTED, None
        except RehearsalRefusal as exc:
            phase, reason = STOP_UNKNOWN, exc.reason
        except KeyboardInterrupt:
            f.interrupts += 1
            phase, reason = STOP_UNKNOWN, "stop_interrupted"
        if phase == STOP_UNKNOWN:
            disposition = EXIT_STOP_UNKNOWN
        elif f.unresolved:
            disposition = EXIT_UNKNOWN
        elif f.interrupts:
            disposition = EXIT_INTERRUPTED
        else:
            disposition = code
        held = phase == STOP_UNKNOWN or disposition == EXIT_UNKNOWN
        seen, seq = f.interrupts, len(f.docs)
        synced: list[int] = []
        try:
            f.record(phase, app_id=f.app_id, after=after, reason=reason, interrupts=seen,
                     context_exit=f.context_exit, exit_code=disposition, held=held, unresolved=list(f.unresolved),
                     recovery=f.recovery, on_synced=synced.append, stage=stage_dir(f.fdir))
        except (OSError, KeyboardInterrupt) as exc:   # V9-2: a stage_not_owned refusal is an OSError too
            if not (synced == [seq] and _record_landed(f, seq, phase, disposition)):
                error = exc.reason if isinstance(exc, RehearsalRefusal) else type(exc).__name__
                return _record_unconfirmed(f, seq, phase, reason, disposition, seen, error)
        return f.commit(disposition, f.interrupts - seen)


def _visible_record(folder: Path, seq: int, phase: str, disposition: int) -> dict | None:
    """One bounded re-read of a record whose write raised: the complete record as written, or None. V7-1: the
    folder is the fit folder (the chain name) or the stage folder (the staged bytes)."""
    try:
        doc = json.loads(_read_bounded(folder / f"{seq:02d}_{phase}.json", RECORD_INPUT_MAX).decode("utf-8"))
    except (OSError, UnicodeDecodeError, ValueError, KeyboardInterrupt):
        return None
    if (type(doc) is dict and doc.get("schema") == RECORD_SCHEMA and doc.get("seq") == seq
            and doc.get("phase") == phase and doc.get("exit_code") == disposition):
        return doc
    return None


def _record_landed(f: _Fit, seq: int, phase: str, disposition: int) -> bool:
    """V4-1: after a stop-record write raised AFTER its sync positively completed (V6-1), one bounded re-read
    decides whether the complete record is there under its chain name."""
    doc = _visible_record(f.fdir, seq, phase, disposition)
    if doc is None:
        return False
    if len(f.docs) == seq:
        f.docs.append(doc)
    return True


def _record_unconfirmed(f: _Fit, seq: int, phase: str, reason: str | None, disposition: int, seen: int,
                        error: str = "unknown") -> int:
    """V6-1: the stop record's sync did not positively complete (it failed, or was interrupted before it returned),
    so its durability is unknown even if its bytes are visible. The outcome is exit 23 with a bounded diagnostic.
    The unconfirmed bytes are never rewritten and the stop is never resent.
    V7-1: the unconfirmed record never got its chain name (the witness), so the chain still ends before it and the
    ordinary close refuses ``close_phase`` (fit 2 refuses ``fit1_not_closed_valid``) without relying on any later
    write. The held record below is diagnostic only: it names the staged bytes when it can be written, and its
    failure changes neither the exit code nor the refusal.
    V9-2: ``error`` names what failed (an exception type, or a typed refusal such as ``stage_not_owned``)."""
    print(f"launcher stop outcome NOT confirmed durable: phase {phase} reason {reason} error {error} "
          f"app_id {f.app_id}. {PI_STOP_INSTRUCTION}", file=sys.stderr)
    stage = stage_dir(f.fdir)
    visible = _visible_record(stage, seq, phase, disposition)
    with contextlib.suppress(OSError, KeyboardInterrupt):  # the diagnostic above already reports the outcome
        f.record(HELD, reason="stop_record_unconfirmed", stop_phase=phase, stop_exit_code=disposition,
                 stop_record_visible=visible is not None, stop_record_staged=f"{stage.name}/{seq:02d}_{phase}.json",
                 record_error=error, app_id=f.app_id, unresolved=list(f.unresolved), exit_code=EXIT_RECORD_FAILED)
    return f.commit(EXIT_RECORD_FAILED, f.interrupts - seen)


# ---- (h) the PI close ----

def _closed_witness(fdir: Path, run_id: str, fit: str, seq: int, fields: Mapping[str, Any]) -> bool:
    """V9-1: the witness decides. True only when the chain, read exactly as the fit-2 precheck reads it, ends at
    THIS CLOSED record (its seq and every field just written); a damaged or unreadable chain is False (and fit 2
    refuses it too), so the reported close outcome and fit-2 admission always agree."""
    try:
        docs = read_chain(fdir, run_id, fit)
    except (OSError, KeyboardInterrupt):   # RehearsalRefusal (record_chain_damaged) is an OSError
        return False
    last = docs[-1] if docs else {}
    return (len(docs) == seq + 1 and last.get("phase") == CLOSED
            and all(last.get(k) == v for k, v in fields.items()))


def close_fit(state_dir: Path, run_id: str, fit: str, *, bindings: Bindings, outcome: dict | None = None,
              hold_after_commit: bool = False) -> int:
    """The PI's post-stop close: stopped, no running container, the own App, and a post-stop cost of at most
    US$2.50 (a higher cost closes the fit and ends the run: no further fit starts). A1b binds the PI close witness
    (PI_CLOSE_BINDING), which reads the CLI's --pi-close-witness from its context and keeps its own typed reason.
    V9-1: the CLOSED write (write, sync, link, notification) runs with Ctrl-C deferred and counted, and the outcome
    is committed into ``outcome`` (the CLI's dict) before close returns: exit 0 exactly when the CLOSED chain record
    exists (decided by the witness if an exception surfaces), otherwise ``close_record_unconfirmed``. With
    ``hold_after_commit`` (the CLI) the counting handler stays installed through the CLI handoff.
    V9-2: the stage folder must be a separate, owned directory (``owned_stage``) before anything is staged."""
    binding = bindings.pi_close
    refuse_unless(type(binding) is GateBinding and callable(binding.verify) and binding.producer,
                  "pi_close_unbound", "no reviewed PI close binding exists; the fit stays open")
    fdir = fit_dir(state_dir, run_id, fit)
    docs = read_chain(fdir, run_id, fit)   # damage refuses record_chain_damaged
    # V7-1: a stop_requested chain record exists only after its sync returned (the staged witness); without it the
    # latest record is something else and close refuses, whatever was or was not written after a storage error.
    refuse_unless(docs and docs[-1].get("phase") == STOP_REQUESTED, "close_phase",
                  "close needs an acknowledged stop as the latest record")
    refuse_unless(not any(d.get("phase") == HELD or d.get("held") is True for d in docs), "close_held",
                  "a held fit (an unresolved liability) is never closed here; " + PI_STOP_INSTRUCTION)
    app_id = docs[-1]["app_id"]
    collected = [d for d in docs if d.get("phase") in (COLLECTED, COLLECT_FAILED)]
    # A1b FIX1 (Codex MEDIUM 3): the pure close verifier and its field checks run BEFORE owned_stage, which may
    # create the stage folder; a refused witness leaves the fit folder exactly as it was. A1b FIX1 (reviewer 2
    # LOW 1): the stop record's UTC is in the context, so a read before the stop refuses.
    try:
        w = binding.verify("pi_close", MappingProxyType({"run_id": run_id, "fit": fit, "app_id": app_id,
                                                         "stop_utc": docs[-1].get("utc"),
                                                         "pi_close_witness": bindings.pi_close_witness or ""}))
    except _FAULTS as exc:   # A1b: the bound verifier's own typed refusal keeps its reason
        if isinstance(exc, RehearsalRefusal):
            raise
        w = None
    refuse_unless(isinstance(w, Mapping) and w.get("accepted") is True and w.get("stopped") is True
                  and type(w.get("running_containers")) is int and w["running_containers"] == 0
                  and w.get("app_id") == app_id
                  and _money(w.get("pi_cost_usd")) and type(w.get("origin")) is str
                  and _ORIGIN.fullmatch(w["origin"]) is not None, "pi_close_invalid",
                  "the PI close witness is not an exact stopped, own-App, costed read")
    try:
        cost = Decimal(w["pi_cost_usd"])
    except InvalidOperation:
        raise RehearsalRefusal("pi_close_invalid", "the PI cost is not a decimal") from None
    stage, seq = owned_stage(fdir, stage_dir(fdir)), len(docs)   # V9-2: refuses stage_not_owned (typed)
    refuse_unless(not (stage / f"{seq:02d}_{CLOSED}.json").exists(), "close_unconfirmed",   # V8: never resent
                  "an earlier close record of this fit was never confirmed; it is kept and never rewritten or resent")
    valid = len(collected) == 1 and collected[0].get("phase") == COLLECTED and collected[0].get("status") == "valid"
    f = _Fit(run_id, fit, fdir, docs, outcome=outcome if outcome is not None else {},
             hold_after_commit=hold_after_commit)
    fields = {"app_id": app_id, "result": "valid" if valid else "invalid", "pi_cost_usd": w["pi_cost_usd"],
              "run_ended": cost > FIT_USD_CAP, "origin": w["origin"]}
    synced: list[int] = []
    with _deferred_interrupts(f):   # V9-1: a real Ctrl-C is counted, never raised, across write/sync/link/notify
        try:
            # V8 (Q-V7-1 option A): staged like the stop record; the chain name (the witness that admits fit 2) is
            # created only by the exclusive link after the sync returned, and ``on_synced`` follows that link.
            f.record(CLOSED, on_synced=synced.append, stage=stage, **fields)
        except (OSError, KeyboardInterrupt) as exc:
            if isinstance(exc, RehearsalRefusal):
                raise   # V9-2: stage_not_owned, refused before the staged create or before the link
            # V9-1: decided by the witness, never by the notification alone: a surfaced exception after the link
            # commits; without the chain record nothing admits fit 2 and the staged bytes are kept, never rewritten.
            if synced != [seq] and not _closed_witness(fdir, run_id, fit, seq, fields):
                raise RehearsalRefusal("close_record_unconfirmed", "the close record's sync or witness link did "
                                       "not complete; fit 2 stays blocked") from None
        return f.commit(EXIT_VALID, f.interrupts)   # interrupts counted in the section are late for close


# ---- CLI ----

DEFAULT_BINDINGS = Bindings(GATE_BINDINGS, PI_CLOSE_BINDING, IMAGE_ID, WORKER_SDK_IDENTITY, pinned_config,
                            fit_allowlist=FIT_ALLOWLIST)   # A1


def main(argv: list[str] | None = None, *, adapter: SdkAdapter | None = None,
         bindings: Bindings = DEFAULT_BINDINGS, hold_after_commit: bool = True) -> int:
    """V4-1: the CLI holds the counting Ctrl-C handler after commitment, and an interrupt or refusal that still
    reaches it is mapped to the committed disposition, or to 20 once an effect was attempted; only an interrupt
    before any effect exits 24. FINAL 1605: on exit 20, 22, 23 or 25 the PI's instruction is printed."""
    ap = argparse.ArgumentParser(description="minimal owned two-fit rehearsal launcher (one fit per call)")
    ap.add_argument("op", choices=("fit", "close"))
    ap.add_argument("--run", required=True)
    ap.add_argument("--fit", required=True, choices=FITS)
    ap.add_argument("--state-dir", required=True, type=Path)
    ap.add_argument("--measure-worker-sdk", action="store_true",
                    help="commit 6: the measuring fit (only while the worker SDK identity is unbound; never a pass)")
    ap.add_argument("--pi-witness", default=None, help="A1b: the PI's per-fit witness (JSON; fit only)")
    ap.add_argument("--pi-close-witness", default=None, help="A1b: the PI's close witness (JSON; close only)")
    a = ap.parse_args(argv)
    if a.measure_worker_sdk:
        bindings = dataclasses.replace(bindings, measure_worker_sdk=True)
    if a.pi_witness is not None or a.pi_close_witness is not None:   # A1b: the CLI is the only setter
        bindings = dataclasses.replace(bindings, pi_witness=a.pi_witness, pi_close_witness=a.pi_close_witness)
    outcome: dict = {}
    try:
        check_witness_argv(list(sys.argv[1:] if argv is None else argv))   # A1b FIX1: once, full spelling
        refuse_unless(a.pi_close_witness is None if a.op == "fit" else a.pi_witness is None, "pi_witness_misplaced",
                      "a fit takes only --pi-witness and a close only --pi-close-witness")
        verify_pins()
        if a.op == "close":
            code = close_fit(a.state_dir, a.run, a.fit, bindings=bindings, outcome=outcome,   # V9-1: the commitment
                             hold_after_commit=hold_after_commit)                            # reaches the CLI
        else:
            if adapter is None:
                # the only route to the SDK adapter
                from cxr_rehearsal_launcher import sdk_modal
                adapter = sdk_modal.ModalAdapter()
            code = run_fit(a.state_dir, a.run, a.fit, adapter=adapter, bindings=bindings, outcome=outcome,
                           hold_after_commit=hold_after_commit)
    except RehearsalRefusal as exc:
        if "committed" not in outcome and not outcome.get("effects"):
            print(f"launcher refused {exc.reason}")
            return EXIT_REFUSED
        code = outcome.get("committed", EXIT_UNKNOWN)
        print(f"launcher {a.op} fault after an effect: {exc.reason}", file=sys.stderr)
    except KeyboardInterrupt:
        if "committed" not in outcome and not outcome.get("effects"):
            print(f"launcher {a.op} interrupted exit {EXIT_INTERRUPTED}")
            return EXIT_INTERRUPTED
        code = outcome.get("committed", EXIT_UNKNOWN)
    print(f"launcher {a.op} exit {code} late_interrupts {outcome.get('late_interrupts', 0)}")
    if code in PI_STOP_CODES:
        print(PI_STOP_INSTRUCTION)
    return code


if __name__ == "__main__":
    sys.exit(main())
