"""Partition-access gate and freeze markers (ADR-0004 decisions 14, 18-19 and annex; SPECIFICATION.md §12.2-12.3).

Freeze markers live in ``artifacts/<run_id>/`` and form a hash-linked chain; each is written once and never edited:

1. ``PROTOCOL_TAG.json`` (Freeze 1, human gate): signed tag ``protocol-v4.0.0`` commit and the OSF registration id.
2. ``FROZEN_ENCODERS.json`` (Freeze 2, after S10): checkpoint hashes of every fine-tuned encoder.
3. ``FROZEN_RULES.json`` (end of S14): encoders, transitions, cut-points, ordered rulebooks and tier criteria;
   written before ``validation_gate`` opens.
4. ``FROZEN.json`` (Freeze 3, after S12-S16): the audit bundle, including the certification outcomes.

:func:`require_partition_access` refuses access unless the markers the partition needs exist, parse, and link to
their predecessors. ``purpose`` separates reading outcomes (labels, B values, decisions) from extracting latents
(pixels through a frozen encoder; outcomes stay sealed) and from rule certification on the pooled validation split:

=====================  ==================  ==================  ==================
partition              outcomes            latents             certification
=====================  ==================  ==================  ==================
train                  none                none                (not a role)
validation_select      PROTOCOL_TAG        PROTOCOL_TAG        FROZEN_RULES
validation_gate        FROZEN_RULES        FROZEN_ENCODERS     FROZEN_RULES
test, external_*       FROZEN              FROZEN_ENCODERS     (not a role)
=====================  ==================  ==================  ==================

Every requirement includes the earlier markers of the chain. Unknown partitions or purposes are refused.
Standard library only.
"""

from __future__ import annotations

import dataclasses
import json
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

from cxr_audit.provenance.hashing import is_sha256, sha256_file
from cxr_audit.provenance.status import utc_now, write_json_atomic

PROTOCOL_TAG = "PROTOCOL_TAG.json"
FROZEN_ENCODERS = "FROZEN_ENCODERS.json"
FROZEN_RULES = "FROZEN_RULES.json"
FROZEN = "FROZEN.json"
MARKER_CHAIN = (PROTOCOL_TAG, FROZEN_ENCODERS, FROZEN_RULES, FROZEN)
# Decision 36 (D54): S05 reads only CheXpert and may start before Freeze 1 under this lock, kept in ``protocol/``;
# it sits outside the hash-linked chain above.
S05_RECIPE_LOCK = "S05_RECIPE_LOCK.json"
PROTOCOL_TAG_NAME = "protocol-v4.0.0"

PURPOSES = ("outcomes", "latents", "certification")
SEALED_EXTERNAL = ("test", "external_rsna", "external_mimic", "mimic_mscxr_selected_positive")
POLICY: dict[str, dict[str, str | None]] = {
    "train": {"outcomes": None, "latents": None},
    "validation_select": {"outcomes": PROTOCOL_TAG, "latents": PROTOCOL_TAG, "certification": FROZEN_RULES},
    "validation_gate": {"outcomes": FROZEN_RULES, "latents": FROZEN_ENCODERS, "certification": FROZEN_RULES},
    **{p: {"outcomes": FROZEN, "latents": FROZEN_ENCODERS} for p in SEALED_EXTERNAL},
}
PARTITIONS = tuple(POLICY)


class PartitionAccessError(PermissionError):
    """Access to a partition was requested before its freeze preconditions hold."""


class MarkerMissing(PartitionAccessError):
    """A required freeze marker is absent."""


class MarkerInvalid(PartitionAccessError):
    """A freeze marker exists but is malformed or does not link to its predecessor."""


_COMMIT = re.compile(r"^[0-9a-f]{40}$")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise MarkerInvalid(message)


def _require_hash_map(name: str, value: Mapping[str, str]) -> None:
    _require(isinstance(value, Mapping) and len(value) > 0, f"{name} must be a non-empty mapping")
    for key, digest in value.items():
        _require(is_sha256(digest), f"{name}[{key!r}] is not a lower-case SHA-256")


@dataclass(frozen=True)
class Marker:
    """Common fields; ``parent_sha256`` is the SHA-256 of the previous marker file (filled by :func:`write_marker`)."""

    FILE: ClassVar[str] = ""
    created_utc: str = field(default_factory=utc_now, kw_only=True)
    parent_sha256: str | None = field(default=None, kw_only=True)

    def validate(self) -> None:
        _require(bool(self.created_utc), f"{self.FILE}: created_utc missing")

    def to_dict(self) -> dict[str, Any]:
        return {"marker": self.FILE, **dataclasses.asdict(self)}


@dataclass(frozen=True)
class ProtocolTagMarker(Marker):
    FILE: ClassVar[str] = PROTOCOL_TAG
    tag: str
    tag_commit: str
    osf_registration_id: str

    def validate(self) -> None:
        super().validate()
        _require(self.tag == PROTOCOL_TAG_NAME, f"{self.FILE}: tag must be {PROTOCOL_TAG_NAME}, not {self.tag!r}")
        _require(bool(_COMMIT.match(self.tag_commit or "")), f"{self.FILE}: tag_commit must be a 40-hex commit")
        _require(bool((self.osf_registration_id or "").strip()), f"{self.FILE}: osf_registration_id missing")


@dataclass(frozen=True)
class FrozenEncodersMarker(Marker):
    FILE: ClassVar[str] = FROZEN_ENCODERS
    checkpoints: dict[str, str]          # fit_id -> checkpoint SHA-256 (all fine-tuned encoders, S07 and S08)

    def validate(self) -> None:
        super().validate()
        _require_hash_map(f"{self.FILE}: checkpoints", self.checkpoints)


@dataclass(frozen=True)
class FrozenRulesMarker(Marker):
    FILE: ClassVar[str] = FROZEN_RULES
    transitions: dict[str, str]          # artifact name -> SHA-256 (full-train T and cross-fit T_k per cell and seed)
    cut_points: dict[str, str]
    rulebooks: dict[str, str]            # ordered production rulebooks (rulebook.json) per cell and head
    tier_criteria_sha256: str            # canonical-JSON hash of configs/v4/rules.yaml `certification`

    def validate(self) -> None:
        super().validate()
        for name in ("transitions", "cut_points", "rulebooks"):
            _require_hash_map(f"{self.FILE}: {name}", getattr(self, name))
        _require(is_sha256(self.tier_criteria_sha256), f"{self.FILE}: tier_criteria_sha256 is not a SHA-256")


@dataclass(frozen=True)
class FrozenBundleMarker(Marker):
    FILE: ClassVar[str] = FROZEN
    thresholds: dict[str, str]
    certification: dict[str, str]        # tier-labelled rulebooks and certification outcomes after S16
    other: dict[str, str] = field(default_factory=dict)   # e.g. ETM operators (S15), detector

    def validate(self) -> None:
        super().validate()
        for name in ("thresholds", "certification"):
            _require_hash_map(f"{self.FILE}: {name}", getattr(self, name))
        if self.other:
            _require_hash_map(f"{self.FILE}: other", self.other)


MARKER_TYPES: dict[str, type[Marker]] = {
    PROTOCOL_TAG: ProtocolTagMarker,
    FROZEN_ENCODERS: FrozenEncodersMarker,
    FROZEN_RULES: FrozenRulesMarker,
    FROZEN: FrozenBundleMarker,
}


def _predecessor(name: str) -> str | None:
    index = MARKER_CHAIN.index(name)
    return MARKER_CHAIN[index - 1] if index > 0 else None


def write_marker(run_root: str | os.PathLike[str], marker: Marker) -> Path:
    """Write a freeze marker once; refuses overwrites and a missing predecessor; links the predecessor hash."""

    root = Path(run_root)
    target = root / marker.FILE
    if target.exists():
        raise FileExistsError(f"{target} exists; freeze markers are immutable")
    parent = _predecessor(marker.FILE)
    if parent is not None:
        parent_path = root / parent
        if not parent_path.is_file():
            raise MarkerMissing(f"{marker.FILE} requires {parent} in {root}")
        marker = dataclasses.replace(marker, parent_sha256=sha256_file(parent_path))
    marker.validate()
    return write_json_atomic(target, marker.to_dict())


def read_marker(run_root: str | os.PathLike[str], name: str) -> Marker:
    root = Path(run_root)
    path = root / name
    if not path.is_file():
        raise MarkerMissing(f"{name} not found in {root}")
    try:
        with path.open(encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise MarkerInvalid(f"{path}: unreadable marker ({exc})") from exc
    cls = MARKER_TYPES[name]
    _require(isinstance(data, dict) and data.pop("marker", None) == name, f"{path}: wrong or missing marker kind")
    try:
        marker = cls(**data)
    except TypeError as exc:
        raise MarkerInvalid(f"{path}: fields do not match the {cls.__name__} schema ({exc})") from exc
    marker.validate()
    parent = _predecessor(name)
    if parent is not None:
        parent_path = root / parent
        if not parent_path.is_file():
            raise MarkerMissing(f"{name} requires {parent} in {root}")
        _require(marker.parent_sha256 == sha256_file(parent_path), f"{path}: parent hash does not match {parent}")
    return marker


def required_markers(partition: str, purpose: str = "outcomes") -> tuple[str, ...]:
    if partition not in POLICY:
        raise ValueError(f"unknown partition {partition!r}; expected one of {PARTITIONS}")
    if purpose not in PURPOSES:
        raise ValueError(f"unknown purpose {purpose!r}; expected one of {PURPOSES}")
    roles = POLICY[partition]
    if purpose not in roles:
        raise PartitionAccessError(f"{partition} has no {purpose!r} role")
    last = roles[purpose]
    if last is None:
        return ()
    return MARKER_CHAIN[: MARKER_CHAIN.index(last) + 1]


def require_partition_access(partition: str, run_root: str | os.PathLike[str], purpose: str = "outcomes") -> tuple[str, ...]:
    """Refuse (raise :class:`PartitionAccessError`) unless every required marker exists, validates and links.

    Returns the markers that were checked.
    """

    needed = required_markers(partition, purpose)
    for name in needed:
        read_marker(run_root, name)
    return needed
