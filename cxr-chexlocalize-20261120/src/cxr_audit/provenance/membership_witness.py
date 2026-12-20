"""Label-free source-owner membership witness W: shared wire, limits and strict codec (F-1 increment 0, revision 1).

W names exactly which ordered validation_select members a later, separately authorized F-1 read may open, and the
split, release, recipe/config and provenance identities it was prepared from. It carries no pixel, label, canvas or
file digest and authorizes nothing by itself (N4 contract revision 2; integrator literal FINAL of 22 October 2026).
The nested objects are the single wire of the I1 disposition (23 October 2026), adopted from the S1 proposal.
This module is pure: no file, path, network or subprocess I/O and no cryptography. The S1 producer and the F-1
verifier import these constants and this codec; neither keeps a copy. Increment 0 admits generated fixtures only.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import re
from collections.abc import Mapping
from typing import Any

WITNESS_SCHEMA = "cxr_audit.source_owner_membership_witness/1"
MEMBER_IDENTITY_DOMAIN = "cxr_audit.s01.meta.sample_id/padchest_gr"
MEMBER_KEY_PREFIX = "padchest_gr/"                  # exact S01 meta.sample_id: cohort prefix + unmodified ImageID
WITNESS_MODES = ("synthetic_fixture",)              # no production mode exists in increment 0
SCOPE = {"dataset": "padchest_gr", "partition": "validation_select", "purpose": "membership_only"}
SYNTHETIC_ATTRIBUTION = "synthetic_source_owner_attribution_only"   # attribution only: no signature or approval
FIELDS = frozenset({"schema", "mode", "scope", "source_release_identity", "s01_split_assignment",
                    "recipe_config_identities", "source_owner_provenance", "member_identity_domain",
                    "member_count", "members"})
RECIPE_CONFIG_FIELDS = frozenset({"preprocessing_sha256", "adapter_sha256", "cohort_config_sha256",
                                  "split_config_sha256"})


@dataclasses.dataclass(frozen=True)
class WitnessLimits:
    """One bound set for producer and consumer; overflow refuses, nothing is truncated or sampled."""
    max_members: int = 65_536
    max_witness_bytes: int = 64 * 2**20
    max_descriptor_bytes: int = 2**20
    max_metadata_input_bytes: int = 256 * 2**20
    max_total_input_bytes: int = 512 * 2**20
    max_member_key_bytes: int = 512
    max_identity_bytes: int = 128
    max_provenance_refs: int = 64
    max_json_depth: int = 16


WITNESS_LIMITS = WitnessLimits()
_HEX64 = re.compile(r"[0-9a-f]{64}")


class WitnessError(ValueError):
    """W is malformed, out of bounds or not canonical; nothing it names may be read."""


@dataclasses.dataclass(frozen=True)
class Witness:
    sha256: str                                     # of the exact canonical bytes
    mode: str
    member_keys: tuple[str, ...]                    # authoritative split order, never re-sorted
    document: dict[str, Any]                        # a fresh parse owned by the caller


def require(ok, message):
    if not ok:
        raise WitnessError(message)


def _utf8(value, what):
    require(type(value) is str, f"W {what} must be text")
    try:
        return value.encode("utf-8")
    except UnicodeEncodeError:
        raise WitnessError(f"W {what} is not valid UTF-8") from None


def _identity(value, what):
    """An opaque identity label: non-empty, bounded, no control character, compared as exact bytes."""
    require(0 < len(_utf8(value, what)) <= WITNESS_LIMITS.max_identity_bytes
            and not any(ord(c) < 0x20 or ord(c) == 0x7F for c in value),
            f"W {what} must be identity text of at most {WITNESS_LIMITS.max_identity_bytes} UTF-8 bytes")


def _hex(value, what):
    require(type(value) is str and _HEX64.fullmatch(value) is not None, f"W {what} must be a lowercase SHA-256")


def _input_bytes(value, what):
    require(type(value) is int and 0 < value <= WITNESS_LIMITS.max_metadata_input_bytes,
            f"W {what} must be a positive integer within the shared metadata input bound")


def _object(value, keys, what):
    require(type(value) is dict and set(value) == keys, f"W {what} must have exactly the keys {sorted(keys)}")
    return value


def _depth(value, depth=1):
    require(depth <= WITNESS_LIMITS.max_json_depth, "W nesting exceeds the shared depth bound")
    if type(value) is dict:
        for item in value.values():
            _depth(item, depth + 1)
    elif type(value) is list:
        for item in value:
            _depth(item, depth + 1)


def _member_key(key):
    require(len(_utf8(key, "member key")) <= WITNESS_LIMITS.max_member_key_bytes,
            "W member key exceeds the shared byte bound")
    require(key.startswith(MEMBER_KEY_PREFIX) and len(key) > len(MEMBER_KEY_PREFIX),
            f"W member key is not in {MEMBER_IDENTITY_DOMAIN}")
    require(not any(ord(c) < 0x20 or ord(c) == 0x7F for c in key), "W member key contains a control character")


def _captured_file(value, identity, what, extra=frozenset()):
    """An exact captured input: its identity label plus the SHA-256 and length of its bytes."""
    _object(value, {identity, "sha256", "bytes"} | extra, what)
    _identity(value[identity], f"{what} {identity}")
    _hex(value["sha256"], f"{what} sha256")
    _input_bytes(value["bytes"], f"{what} bytes")
    return value


def validate(doc: Mapping[str, Any]) -> tuple[str, ...]:
    """Check W's complete shape; return its member keys in order. Raises :class:`WitnessError`."""
    require(type(doc) is dict, "W must be a JSON object")
    _depth(doc)
    _object(doc, FIELDS, "document")
    require(doc["schema"] == WITNESS_SCHEMA, f"W schema must be {WITNESS_SCHEMA}")
    require(doc["mode"] in WITNESS_MODES, "W mode must be synthetic_fixture: increment 0 has no production route")
    require(type(doc["scope"]) is dict and doc["scope"] == SCOPE, f"W scope must be exactly {SCOPE}")
    release = _object(doc["source_release_identity"], {"dataset", "release_id"}, "source_release_identity")
    require(release["dataset"] == "padchest_gr", "W source release must be padchest_gr")
    _identity(release["release_id"], "source release_id")
    split = _captured_file(doc["s01_split_assignment"], "assignment_identity", "s01_split_assignment")
    configs = _object(doc["recipe_config_identities"], RECIPE_CONFIG_FIELDS, "recipe_config_identities")
    for key in sorted(RECIPE_CONFIG_FIELDS):
        _hex(configs[key], f"recipe/config {key}")
    provenance = _captured_file(doc["source_owner_provenance"], "capture_identity", "source_owner_provenance",
                                frozenset({"attribution"}))
    require(provenance["attribution"] == SYNTHETIC_ATTRIBUTION,
            f"W source-owner attribution must be {SYNTHETIC_ATTRIBUTION}: increment 0 has synthetic captures only")
    require(split["bytes"] + provenance["bytes"] <= WITNESS_LIMITS.max_total_input_bytes,
            "W captured inputs exceed the shared total input bound")
    require(doc["member_identity_domain"] == MEMBER_IDENTITY_DOMAIN,
            f"W member identity domain must be {MEMBER_IDENTITY_DOMAIN}")
    count, members = doc["member_count"], doc["members"]
    require(type(count) is int and count > 0, "W member_count must be a positive integer")
    require(count <= WITNESS_LIMITS.max_members, "W member_count exceeds the shared bound")
    require(type(members) is list and len(members) == count, "W members must be a list of exactly member_count")
    keys = []
    for position, member in enumerate(members):
        _object(member, {"ordinal", "source_member_key"}, "member")
        require(type(member["ordinal"]) is int and member["ordinal"] == position,
                "W ordinals must be contiguous, zero-based and in list order")
        _member_key(member["source_member_key"])
        keys.append(member["source_member_key"])
    require(len(set(keys)) == len(keys), "W member keys repeat")
    return tuple(keys)


def canonical_witness_bytes(doc: Mapping[str, Any]) -> bytes:
    """The only W serialization: validated, sorted keys, compact, UTF-8, one trailing LF."""
    validate(doc)
    raw = (json.dumps(doc, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
           + "\n").encode("utf-8")
    require(len(raw) <= WITNESS_LIMITS.max_witness_bytes, "W exceeds the shared byte bound")
    return raw


def _pairs(items):
    result = {}
    for key, value in items:
        require(key not in result, "W repeats a JSON key")
        result[key] = value
    return result


def _no_float(_):
    raise WitnessError("W contains a non-integer number")


def parse_witness(raw: bytes) -> Witness:
    """Strictly parse exact W bytes: bounded before decoding, and refused unless they are the canonical form."""
    require(type(raw) is bytes, "W must be supplied as bytes")
    require(len(raw) <= WITNESS_LIMITS.max_witness_bytes, "W exceeds the shared byte bound")
    try:
        text = raw.decode("utf-8")
        doc = json.loads(text, object_pairs_hook=_pairs, parse_float=_no_float, parse_constant=_no_float)
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise WitnessError("W is not strict UTF-8 JSON") from None
    except RecursionError:
        raise WitnessError("W nesting exceeds the shared depth bound") from None
    except WitnessError:
        raise
    except ValueError:                  # L1: e.g. an integer literal past the integer-string digit limit
        raise WitnessError("W has a number the strict decoder cannot convert") from None
    keys = validate(doc)
    require(canonical_witness_bytes(doc) == raw, "W bytes are not the canonical serialization")
    return Witness(witness_sha256(raw), doc["mode"], keys, doc)


def witness_sha256(raw: bytes) -> str:
    """SHA-256 of the exact W bytes, the value a validation_read record binds."""
    require(type(raw) is bytes, "W must be supplied as bytes")
    return hashlib.sha256(raw).hexdigest()
