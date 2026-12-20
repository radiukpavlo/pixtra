"""Two-fit rehearsal release tuple and M-5 input consistency (increment I-a): pure checks that are never authority.

Rulings: I-a of ``requests/20261026-0521_Codex_integrator_to_Stream2_I_A_GO_RT_CR_LG_REVIEWED_DESIGN_RULINGS.md``,
with D6-R4 and D6-R5 of ``requests/20261026-0427_Codex_integrator_to_Stream2_D6_R1_R6_DESIGN_RULINGS_AND_NEXT_PREREQUISITES.md``.
The rehearsal stays NOT_LAUNCHED.

* **Consistency, not authority.** :func:`check_release` compares supplied raw bytes with each other and with expected
  pins. A pass means the data agree. It does not authenticate who wrote a file, it is not an operational acceptance,
  and it grants nothing: :class:`ReleaseCheck` always reports ``CONSISTENT_NONOPERATIONAL``, and no field, flag or
  argument turns it into approval.
* **Expected pins come from outside.** :class:`ExpectedPins` is what a later controlled authority boundary supplies:
  the whole expected release tuple and the expected operational-manifest SHA-256. Without it nothing is checked
  (``expected_authority_unavailable``); the caller's own files never bootstrap their own expectation.
  :class:`OperationalAdapters` is that boundary, and nothing in this module supplies one (``authority_unavailable``).
* **The inputs** (D6-R4): the release tuple (run, the two fits in order, commit and tree, the reviewed source-manifest
  SHA-256, the literal image ID, the terms SHA-256 and schema, the client runtime, the collector and storage identity,
  the USD 5 scope and the author's vendor); the source manifest; the integrator's operational acceptance and the
  other-vendor operational APPROVE, both naming the tuple; the root operational manifest that collects their hashes;
  and the PI's credit and rate entry, which names that manifest and the PI1857 authority.
* **Freshness from supplied times only.** Times are data: the PI's ``observed_utc`` must be after both reviews, not
  after the fit's supplied L1 time, and at most 2 hours before it (an engineering limit, 0427 D6-R4). Nothing here
  reads a clock or the environment.
* **The source manifest is checked as text.** Each entry is a relative POSIX path under ``src/cxr_audit/`` ending in
  ``.py``, with its SHA-256 and size. Absolute paths, traversal, hidden or secret-like names, directories, duplicates
  and unsorted entries refuse. No path is read, resolved or listed.

This module reads no file, environment variable or clock, imports no cloud client, and changes no frame, marker or
journal schema. Every record is strict canonical JSON (:func:`~cxr_audit.cloud.rehearsal_terms.parse_strict`):
duplicate keys, floats and NaN refuse, ``True`` is never the integer 1, and money travels as decimal strings.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from cxr_audit.cloud.rehearsal_terms import (
    FIT_USD_CAP,
    FITS,
    PI_M4_AUTHORITY_SHA256,
    RECORD_MAX,
    REHEARSAL_PURPOSE,
    TERMS_SCHEMA_V2,
    USD_CEILING,
    RateEntry,
    RehearsalRefusal,
    canonical_bytes,
    check_run_fit,
    decimal_term,
    parse_strict,
    rate_entry,
    refuse_unless,
    sha256_hex,
    utc_seconds,
)

RELEASE_SCHEMA = "cxr_audit.rehearsal_release_tuple/1"
SOURCE_MANIFEST_SCHEMA = "cxr_audit.rehearsal_source_manifest/1"
REVIEW_SCHEMA = "cxr_audit.rehearsal_operational_review/1"
OPERATIONAL_MANIFEST_SCHEMA = "cxr_audit.rehearsal_operational_manifest/1"
CREDIT_SCHEMA = "cxr_audit.rehearsal_pi_credit_entry/1"
IMAGE_ID = "im-c6kqIE0ok3hq8vPhGdnC4B"          # the existing S04 image; a literal string check, never a lookup
OPERATIONAL_SCOPE = "two_fit_synthetic_rehearsal_operation"
ROLES: Mapping[str, str] = MappingProxyType({"integrator": "integrator_operational_acceptance",
                                             "other_vendor": "other_vendor_operational_approval"})
VERDICTS: Mapping[str, str] = MappingProxyType({"integrator_operational_acceptance": "ACCEPT",
                                                "other_vendor_operational_approval": "APPROVE"})
FRESHNESS_S = 2 * 3600                          # an engineering limit (0427 D6-R4), not a provider or PI term
NONOPERATIONAL = "CONSISTENT_NONOPERATIONAL"
MANIFEST_MAX_ENTRIES = 512                      # engineering bounds on one reviewed source manifest
MANIFEST_FILE_MAX = 2**24
SOURCE_ROOT = ("src", "cxr_audit")
SECRET_WORDS = ("secret", "token", "credential", "passw", "private_key", "apikey", "api_key")

RELEASE_FIELDS = frozenset({"schema", "run_id", "fits", "commit", "tree", "source_manifest_sha256", "image_id",
                            "terms", "runtime", "collector", "scope", "author_vendor"})
TERMS_FIELDS = frozenset({"sha256", "schema"})
RUNTIME_FIELDS = frozenset({"image", "lock_sha256", "recipe_sha256"})
COLLECTOR_FIELDS = frozenset({"identity_sha256", "storage_sha256"})
SCOPE_FIELDS = frozenset({"purpose", "usd_ceiling", "fit_usd_cap"})
ENTRY_FIELDS = frozenset({"path", "sha256", "bytes"})
REVIEW_FIELDS = frozenset({"schema", "role", "scope", "verdict", "release_sha256", "run_id", "fits", "vendor",
                           "reviewed_utc"})
OPERATIONAL_FIELDS = frozenset({"schema", "release_sha256", "reviews"})
CREDIT_FIELDS = frozenset({"schema", "run_id", "fit", "operational_manifest_sha256", "pi_authority_sha256",
                           "observed_utc", "credits_usd", "rate_usd_per_s"})

_HEX40 = re.compile(r"[0-9a-f]{40}")
_HEX64 = re.compile(r"[0-9a-f]{64}")
_DOCKER_IMAGE = re.compile(r"sha256:[0-9a-f]{64}")
_VENDOR = re.compile(r"[a-z][a-z0-9_-]{0,31}")
_COMPONENT = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}")


def _hex(value: Any, pattern: re.Pattern[str] = _HEX64) -> bool:
    return type(value) is str and pattern.fullmatch(value) is not None


def _fields(obj: Any, fields: frozenset[str], reason: str, what: str) -> dict:
    refuse_unless(type(obj) is dict and set(obj) == fields, reason, f"{what} lacks or adds a field")
    return obj


def _record(raw: Any, reason: str, what: str) -> Any:
    """Strict canonical JSON with one trailing LF; any parse failure is ``reason``, never the raw text."""
    try:
        return parse_strict(raw, limit=RECORD_MAX, canonical=True)
    except RehearsalRefusal:
        raise RehearsalRefusal(reason, f"{what} is not a strict canonical record") from None


# ---- the release tuple ----

def _release(obj: Any, reason: str) -> dict:
    """The tuple's structure and exact types; the fits are exactly ``FITS`` in order and the image is the literal."""
    doc = _fields(obj, RELEASE_FIELDS, reason, "the release tuple")
    refuse_unless(doc["schema"] == RELEASE_SCHEMA, reason, "the release tuple has another schema")
    check_run_fit(doc["run_id"], FITS[0])
    refuse_unless(type(doc["fits"]) is list and doc["fits"] == list(FITS), "fit_order_invalid",
                  "the release names exactly convnext_tiny then resnet50")
    refuse_unless(_hex(doc["commit"], _HEX40) and _hex(doc["tree"], _HEX40), reason,
                  "the commit and tree are 40-hex Git object IDs")
    refuse_unless(_hex(doc["source_manifest_sha256"]), reason, "the source-manifest digest is not 64-hex")
    check_image_id(doc["image_id"])
    terms = _fields(doc["terms"], TERMS_FIELDS, reason, "the terms pin")
    refuse_unless(_hex(terms["sha256"]) and terms["schema"] == TERMS_SCHEMA_V2, reason,
                  "the terms pin is a 64-hex digest of a /2 terms record")
    runtime = _fields(doc["runtime"], RUNTIME_FIELDS, reason, "the runtime pin")
    refuse_unless(_hex(runtime["image"], _DOCKER_IMAGE) and _hex(runtime["lock_sha256"])
                  and _hex(runtime["recipe_sha256"]), reason,
                  "the runtime pin is a local image ID and two 64-hex digests")
    collector = _fields(doc["collector"], COLLECTOR_FIELDS, reason, "the collector pin")
    refuse_unless(_hex(collector["identity_sha256"]) and _hex(collector["storage_sha256"]), reason,
                  "the collector pin is two 64-hex digests")
    scope = _fields(doc["scope"], SCOPE_FIELDS, reason, "the scope")
    refuse_unless(scope["purpose"] == REHEARSAL_PURPOSE, reason, "the scope is not the two-fit rehearsal")
    try:
        ceiling, cap = decimal_term(scope["usd_ceiling"], "usd_ceiling"), decimal_term(scope["fit_usd_cap"],
                                                                                         "fit_usd_cap")
    except RehearsalRefusal:
        raise RehearsalRefusal(reason, "the scope's money is not decimal strings") from None
    refuse_unless(ceiling == USD_CEILING and cap == FIT_USD_CAP, reason,
                  "the scope is not the existing USD 5 ceiling with the USD 2.50 per-fit cap")
    refuse_unless(type(doc["author_vendor"]) is str and _VENDOR.fullmatch(doc["author_vendor"]) is not None, reason,
                  "the author's vendor is not a short lowercase name")
    return doc


def check_image_id(value: Any) -> None:
    """The literal image ID: a string comparison only, never an SDK lookup or hydration."""
    refuse_unless(type(value) is str and value == IMAGE_ID, "image_id_mismatch",
                  "the image is not the literal reviewed image ID")


@dataclass(frozen=True)
class ExpectedPins:
    """What a later controlled authority boundary supplies: the whole expected release tuple and the expected
    operational-manifest SHA-256. Data only; holding one is not an approval."""
    release: Mapping[str, Any]
    operational_manifest_sha256: str


def expected_pins(release: Any, operational_manifest_sha256: Any) -> ExpectedPins:
    """Structure-checked expected pins; the tuple must be a valid release tuple in its own right."""
    doc = _release(release, "expected_authority_invalid")
    refuse_unless(_hex(operational_manifest_sha256), "expected_authority_invalid",
                  "the expected operational-manifest digest is not 64-hex")
    return ExpectedPins(MappingProxyType(dict(doc)), operational_manifest_sha256)


@dataclass(frozen=True)
class OperationalAdapters:
    """The boundary a later controlled root launch fills. ``expected_pins`` returns :class:`ExpectedPins`. Nothing
    in this module or increment supplies it, so every operational path is ``authority_unavailable``."""
    expected_pins: Callable[[], ExpectedPins] | None = None


def resolve_expected(adapters: Any) -> ExpectedPins:
    refuse_unless(type(adapters) is OperationalAdapters and adapters.expected_pins is not None,
                  "authority_unavailable", "no controlled expected-pin boundary is available")
    try:
        pins = adapters.expected_pins()
    except Exception:  # noqa: BLE001 - a boundary that raises grants nothing; its text is never echoed
        raise RehearsalRefusal("boundary_failed", "the expected-pin boundary failed") from None
    refuse_unless(type(pins) is ExpectedPins, "boundary_invalid", "the expected-pin boundary returned another type")
    return pins


# ---- the source manifest (text only) ----

def check_manifest_path(path: Any) -> None:
    """A safe relative source path under ``src/cxr_audit/`` ending in ``.py``; checked as text, never resolved."""
    refuse_unless(type(path) is str and 0 < len(path) <= 255, "manifest_path_unsafe", "a path is not a short string")
    refuse_unless("\\" not in path and ":" not in path and not path.startswith("/"), "manifest_path_unsafe",
                  "a path is absolute or not POSIX")
    parts = path.split("/")
    refuse_unless(all(_COMPONENT.fullmatch(part) is not None for part in parts), "manifest_path_unsafe",
                  "a path has an empty, hidden, traversal or unusual component, or names a directory")
    refuse_unless(tuple(parts[:2]) == SOURCE_ROOT and len(parts) > 2 and parts[-1].endswith(".py"),
                  "manifest_path_unsafe", "a path is not a Python source under src/cxr_audit/")
    refuse_unless("__pycache__" not in parts, "manifest_path_unsafe", "a path is inside a bytecode cache")
    lowered = path.lower()
    refuse_unless(not any(word in lowered for word in SECRET_WORDS), "manifest_path_unsafe",
                  "a path has a secret-like name")


def check_source_manifest(raw: Any) -> tuple[dict, ...]:
    doc = _fields(_record(raw, "manifest_invalid", "the source manifest"), frozenset({"schema", "entries"}),
                  "manifest_invalid", "the source manifest")
    refuse_unless(doc["schema"] == SOURCE_MANIFEST_SCHEMA, "manifest_invalid", "the source manifest's schema")
    entries = doc["entries"]
    refuse_unless(type(entries) is list and 0 < len(entries) <= MANIFEST_MAX_ENTRIES, "manifest_invalid",
                  "the source manifest has no entries or too many")
    for entry in entries:
        _fields(entry, ENTRY_FIELDS, "manifest_invalid", "a manifest entry")
        check_manifest_path(entry["path"])
        refuse_unless(_hex(entry["sha256"]), "manifest_invalid", "an entry's digest is not 64-hex")
        refuse_unless(type(entry["bytes"]) is int and 0 < entry["bytes"] <= MANIFEST_FILE_MAX, "manifest_invalid",
                      "an entry's size is not a positive integer within the bound")
    paths = [entry["path"] for entry in entries]
    refuse_unless(len(set(paths)) == len(paths), "manifest_duplicate", "a path appears twice")
    refuse_unless(paths == sorted(paths), "manifest_invalid", "the entries are not sorted by path")
    return tuple(entries)


# ---- the reviews, the operational manifest and the PI entry ----

def _review(raw: Any, slot: str, release: dict, release_sha: str, l1_s: int) -> tuple[str, int]:
    doc = _fields(_record(raw, "review_invalid", "a review"), REVIEW_FIELDS, "review_invalid", "a review")
    refuse_unless(doc["schema"] == REVIEW_SCHEMA, "review_invalid", "a review has another schema")
    refuse_unless(doc["scope"] == OPERATIONAL_SCOPE, "review_not_operational",
                  "a component or other non-operational review is not an operational review")
    refuse_unless(doc["role"] == ROLES[slot], "review_role_invalid", "a review is not the role its slot requires")
    refuse_unless(doc["verdict"] == VERDICTS[doc["role"]], "review_not_approved",
                  "a review does not give its role's approving verdict")
    refuse_unless(doc["release_sha256"] == release_sha, "review_mismatch", "a review names another release tuple")
    refuse_unless(doc["run_id"] == release["run_id"] and doc["fits"] == release["fits"], "review_mismatch",
                  "a review names another run or other fits")
    refuse_unless(type(doc["vendor"]) is str and _VENDOR.fullmatch(doc["vendor"]) is not None, "review_invalid",
                  "a review's vendor is not a short lowercase name")
    if slot == "other_vendor":
        refuse_unless(doc["vendor"] != release["author_vendor"], "review_not_other_vendor",
                      "the other-vendor review is from the author's vendor")
    try:
        reviewed = utc_seconds(doc["reviewed_utc"], "reviewed_utc")
    except RehearsalRefusal:
        raise RehearsalRefusal("review_invalid", "a review's time is not a UTC instant") from None
    refuse_unless(reviewed <= l1_s, "review_future", "a review is dated after the fit's L1 time")
    return sha256_hex(raw), reviewed


def _credit(raw: Any, run_id: str, fit: str, manifest_sha: str, reviewed: list[int], l1_s: int) -> RateEntry:
    doc = _fields(_record(raw, "credit_entry_invalid", "the PI credit entry"), CREDIT_FIELDS, "credit_entry_invalid",
                  "the PI credit entry")
    refuse_unless(doc["schema"] == CREDIT_SCHEMA, "credit_entry_invalid", "the PI credit entry's schema")
    refuse_unless(doc["run_id"] == run_id and doc["fit"] == fit, "credit_entry_mismatch",
                  "the PI credit entry names another run or fit")
    refuse_unless(doc["operational_manifest_sha256"] == manifest_sha, "credit_entry_mismatch",
                  "the PI credit entry names another operational manifest")
    refuse_unless(doc["pi_authority_sha256"] == PI_M4_AUTHORITY_SHA256, "credit_entry_mismatch",
                  "the PI credit entry does not cite the PI1857 authority")
    try:
        observed = utc_seconds(doc["observed_utc"], "observed_utc")
        decimal_term(doc["credits_usd"], "credits_usd")
        rate = rate_entry(doc["rate_usd_per_s"], doc["observed_utc"][:10])
    except RehearsalRefusal:
        raise RehearsalRefusal("credit_entry_invalid", "the PI credit entry's time or money is malformed") from None
    refuse_unless(rate.usd_per_s > 0, "credit_entry_invalid", "the rate is zero")
    refuse_unless(all(observed > moment for moment in reviewed), "credit_entry_before_review",
                  "the PI observation is not after both operational reviews")
    refuse_unless(observed <= l1_s, "credit_entry_future", "the PI observation is after the fit's L1 time")
    refuse_unless(l1_s - observed <= FRESHNESS_S, "credit_entry_stale",
                  "the PI observation is more than 2 hours before the fit's L1 time")
    return rate


@dataclass(frozen=True)
class ReleaseCheck:
    """The digests that agreed. Consistency only: never authenticated authorship, an operational acceptance or a
    launch authority, whatever the inputs."""
    run_id: str
    fit: str
    release_sha256: str
    source_manifest_sha256: str
    operational_manifest_sha256: str
    reviews: Mapping[str, str]
    credit_sha256: str
    rate: RateEntry

    @property
    def status(self) -> str:
        return NONOPERATIONAL

    def record(self) -> dict:
        return {"status": NONOPERATIONAL, "run_id": self.run_id, "fit": self.fit,
                "release_sha256": self.release_sha256, "source_manifest_sha256": self.source_manifest_sha256,
                "operational_manifest_sha256": self.operational_manifest_sha256, "reviews": dict(self.reviews),
                "credit_sha256": self.credit_sha256}


def check_release(*, expected: ExpectedPins | None, fit: Any, l1_utc: Any, release: Any, source_manifest: Any,
                  integrator_review: Any, other_vendor_review: Any, operational_manifest: Any,
                  credit_entry: Any) -> ReleaseCheck:
    """Check every supplied M-5 input against the expected pins and each other, for one fit, at a supplied L1 time.
    Each input is the exact raw bytes of its canonical record. Nothing is read, looked up or granted."""
    refuse_unless(type(expected) is ExpectedPins, "expected_authority_unavailable",
                  "no expected pins from a controlled authority boundary; nothing is checked")
    pins = expected_pins(dict(expected.release), expected.operational_manifest_sha256)
    refuse_unless(fit in FITS, "fit_invalid", "the fit must be convnext_tiny or resnet50")
    try:
        l1_s = utc_seconds(l1_utc, "l1_utc")
    except RehearsalRefusal:
        raise RehearsalRefusal("release_invalid", "the L1 time is not a UTC instant") from None

    doc = _release(_record(release, "release_invalid", "the release tuple"), "release_invalid")
    for key, value in pins.release.items():
        refuse_unless(doc[key] == value, "release_mismatch", f"the release's {key} is not the expected pin")
    release_sha = sha256_hex(release)

    check_source_manifest(source_manifest)
    refuse_unless(sha256_hex(source_manifest) == doc["source_manifest_sha256"], "manifest_mismatch",
                  "the source manifest is not the one the release names")

    integrator_sha, integrator_utc = _review(integrator_review, "integrator", doc, release_sha, l1_s)
    vendor_sha, vendor_utc = _review(other_vendor_review, "other_vendor", doc, release_sha, l1_s)

    manifest = _fields(_record(operational_manifest, "operational_manifest_invalid", "the operational manifest"),
                       OPERATIONAL_FIELDS, "operational_manifest_invalid", "the operational manifest")
    refuse_unless(manifest["schema"] == OPERATIONAL_MANIFEST_SCHEMA, "operational_manifest_invalid",
                  "the operational manifest's schema")
    refuse_unless(manifest["release_sha256"] == release_sha, "operational_manifest_mismatch",
                  "the operational manifest names another release tuple")
    refuse_unless(manifest["reviews"] == {"integrator": integrator_sha, "other_vendor": vendor_sha},
                  "operational_manifest_mismatch", "the operational manifest does not collect exactly both reviews")
    manifest_sha = sha256_hex(operational_manifest)
    refuse_unless(manifest_sha == pins.operational_manifest_sha256, "operational_manifest_mismatch",
                  "the operational manifest is not the expected one")

    rate = _credit(credit_entry, doc["run_id"], fit, manifest_sha, [integrator_utc, vendor_utc], l1_s)
    return ReleaseCheck(doc["run_id"], fit, release_sha, doc["source_manifest_sha256"], manifest_sha,
                        MappingProxyType({"integrator": integrator_sha, "other_vendor": vendor_sha}),
                        sha256_hex(credit_entry), rate)


def record_bytes(obj: Any) -> bytes:
    """A record's canonical bytes, for generated fixtures and reviewers; the checks above read only supplied bytes."""
    return canonical_bytes(obj, newline=True)


__all__ = [
    "CREDIT_SCHEMA",
    "FRESHNESS_S",
    "IMAGE_ID",
    "NONOPERATIONAL",
    "OPERATIONAL_MANIFEST_SCHEMA",
    "OPERATIONAL_SCOPE",
    "RELEASE_SCHEMA",
    "REVIEW_SCHEMA",
    "ROLES",
    "SOURCE_MANIFEST_SCHEMA",
    "VERDICTS",
    "ExpectedPins",
    "OperationalAdapters",
    "ReleaseCheck",
    "check_image_id",
    "check_manifest_path",
    "check_release",
    "check_source_manifest",
    "expected_pins",
    "record_bytes",
    "resolve_expected",
]
