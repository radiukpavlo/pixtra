"""F-1 W-1: the caller binds W to a successful producer report before the local read endpoint sees it.

Contract: W-1 of ``requests/20261023-2152_stream2_F1_inc3_step10_b31b30c_REVIEW_REQUEST.md`` and the integrator's
rulings Q1 to Q5 of 24 October 2026 in
``requests/20261024-1406_Codex_integrator_to_Stream2_F1_Q1_Q6_and_rehearsal_base_RULINGS.md``. After a refused
publication a W can remain at the producer's ``out``, possibly with tampered bytes, and the endpoint cannot tell
whether a publication succeeded. So the binder:

1. takes W only with a producer report whose outcome is a listed success: no report, a refused report or any other
   shape refuses before W is hashed or passed. Existence of a W file is not success;
2. holds no path and makes no file call. Reading W's bytes once, under S1's two-name, inode and two-link rule on a
   filesystem that keeps hard-link and inode identity, is the obligation of S1's caller, as is passing the report it
   received from the very producer call that published ``out``: the binder cannot prove where a report came from;
3. requires ``len(W) == witness_bytes`` and ``sha256(W) == witness_sha256`` from that same report;
4. leaves the in-force ``validation_read`` record to the endpoint, which authenticates it and binds its
   ``manifest_sha256`` to W, then requires the receipt's W to be exactly the report's ``witness_sha256``, verified
   locally. No second records parser exists;
5. passes exactly those bytes, once, to :func:`~cxr_audit.provenance.freeze_evidence.verify_local_read`.

It never parses W: the endpoint stays the only caller of the shared parser, and its bound, parse, hash and count
checks stay an independent second check of the same bytes. The report's ``read_authorized``, ``upload_authorized``
and ``analysis_eligible`` flags never grant anything; authority comes only from the endpoint's receipt.

No production report schema exists yet, so the production success allowlist is empty and :func:`bind_local_read`
refuses every report. The generated status is admitted only on the internal route, by tests.
"""
from __future__ import annotations

import hashlib
import re

from cxr_audit.provenance import freeze_evidence as fe
from cxr_audit.provenance import membership_witness as mw

# The exact key set of the generated producer's success return (S1 N4 ``26320f9``, ``produce_membership_witness``).
REPORT_FIELDS = frozenset({"stage", "status", "member_count", "witness_sha256", "witness_bytes", "analysis_eligible",
                           "read_authorized", "upload_authorized", "remaining_requirements"})
PRODUCTION_SUCCESS_STATUSES: frozenset[str] = frozenset()    # no production report schema exists yet
GENERATED_SUCCESS_STATUSES = frozenset({"N4_SYNTHETIC_COMPONENT_ONLY"})   # the internal, generated route only
REPORT_STAGE = "S01"
MAX_REQUIREMENTS = 16
_SHA256 = re.compile(r"[0-9a-f]{64}")
_REQUIREMENT = re.compile(r"[A-Z][A-Z0-9_]{0,127}")         # S1's requirement identifiers, never free text


def _count(value, upper):
    return type(value) is int and 1 <= value <= upper


def _requirement(value):
    return type(value) is str and _REQUIREMENT.fullmatch(value) is not None


def _check_report(report, success_statuses):
    """W-1 rule 1. Diagnostics name the rule only, never a report value."""
    fe.require(type(report) is dict and set(report) == REPORT_FIELDS,
               "no successful producer report: W is never taken from a file's existence")
    requirements = report["remaining_requirements"]
    fe.require(type(report["stage"]) is str and report["stage"] == REPORT_STAGE
               and _count(report["member_count"], mw.WITNESS_LIMITS.max_members)
               and type(report["witness_sha256"]) is str and _SHA256.fullmatch(report["witness_sha256"]) is not None
               and _count(report["witness_bytes"], mw.WITNESS_LIMITS.max_witness_bytes)
               and all(report[flag] is False for flag in ("analysis_eligible", "read_authorized", "upload_authorized"))
               and type(requirements) is list and 1 <= len(requirements) <= MAX_REQUIREMENTS
               and all(_requirement(item) for item in requirements),
               "the producer report is not the exact successful report shape")
    fe.require(type(report["status"]) is str and report["status"] in success_statuses,
               "the producer report is not a listed success")


def _check_bytes(report, witness_raw):
    """W-1 rule 3: exact bytes, bounded, of the report's length, then of its SHA-256."""
    fe.require(type(witness_raw) is bytes, "W must be exact bytes")
    fe.require(len(witness_raw) <= mw.WITNESS_LIMITS.max_witness_bytes, "W exceeds the shared byte bound")
    fe.require(len(witness_raw) == report["witness_bytes"], "W's length is not the report's witness_bytes")
    fe.require(hashlib.sha256(witness_raw).hexdigest() == report["witness_sha256"],
               "W's SHA-256 is not the report's witness_sha256")


def _bind_local_read(report, witness_raw, verify, *, success_statuses) -> dict:
    """Internal route: ``verify`` is the local read endpoint applied to W (tests use its internal, ephemeral route)."""
    _check_report(report, success_statuses)
    _check_bytes(report, witness_raw)
    receipt = verify(witness_raw)
    fe.require(type(receipt) is dict and type(receipt.get("witness")) is dict
               and receipt["witness"] == {"sha256": report["witness_sha256"], "status": fe.WITNESS_VERIFIED_LOCAL},
               "the endpoint's receipt does not bind the report's W")
    return receipt


def bind_local_read(report: dict, witness_raw: bytes, bundle: fe.FreezeBundle, records: fe.RecordSet) -> dict:
    """Production caller-side binding, for S1's local route. It refuses every report while no production report
    schema exists, and the production endpoint behind it still refuses at step 1 while no signer is pinned."""
    return _bind_local_read(report, witness_raw, lambda raw: fe.verify_local_read(bundle, records, raw),
                            success_statuses=PRODUCTION_SUCCESS_STATUSES)
