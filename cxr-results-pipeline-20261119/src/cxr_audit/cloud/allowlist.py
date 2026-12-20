"""Cloud-processing exception CPE-CXR-1 (ADR-0004 decisions 10-11, as amended by decisions 31 and 35): the upload allowlist.

Only training-side **derived** artifacts may leave the workstation: letterboxed canvas tensors, their label
tables, and manifests of pseudonymous row keys and hashes, plus the CheXpert-pretrained trunk weights and the exact pinned public ResNet50 ImageNet initializer. Never
original image files, report text, B tables or anything from a sealed partition.

=========================================  ===========  =============================================
dataset / partition                        destination  condition
=========================================  ===========  =============================================
PadChest-GR ``train``                      Modal only  canvas, labels or manifest
PadChest-GR ``validation_select``          Modal only  canvas, labels or manifest
``pretrained_trunk`` / ``chexpert_s05``    Modal only  ``weights`` only; the private single-member
                                                        Modal workspace; never published or
                                                        shared
everything else                            refused      ``validation_gate``, ``test``, RSNA, MIMIC and
                                                        all CheXpert images and canvases never leave
                                                        the workstation
=========================================  ===========  =============================================

MIMIC (MIMIC-CXR, MIMIC-CXR-JPG, Chest ImaGenome, MS-CXR) is refused first and unconditionally (PhysioNet DUA and
its notice of 24 September 2025). CheXpert data are refused next, unconditionally (decision 31: the Stanford
agreement allows a verbatim personal copy and is silent on cloud storage, so images and canvases stay local).
Destination (PI, late 18 October): ``modal`` only. Colab and Drive study use is prohibited.
S03 accepts typed NPY canvases and CSV/Parquet key tables; JSON transport descriptors
are generated from the validated manifest by the transport adapter, not uploaded unchecked. The policy is code, not configuration;
``configs/v4/cloud.yaml`` documents it. Standard library only.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import PurePath
from typing import Any

DESTINATIONS = ("modal",)
ALLOWED_KINDS: dict[str, tuple[str, ...]] = {
    "canvas": (".npy",),
    "labels": (".csv", ".parquet"),
    "manifest": (".csv", ".parquet"),
    "weights": (".pt", ".pth", ".safetensors"),
}
DATA_KINDS = frozenset({"canvas", "labels", "manifest"})
# (dataset, partition) -> (destinations, kinds)
POLICY: dict[tuple[str, str], tuple[frozenset[str], frozenset[str]]] = {
    ("padchest_gr", "train"): (frozenset(DESTINATIONS), DATA_KINDS),
    ("padchest_gr", "validation_select"): (frozenset(DESTINATIONS), DATA_KINDS),
    ("imagenet", "resnet50"): (frozenset(DESTINATIONS), frozenset({"weights"})),
    ("pretrained_trunk", "chexpert_s05"): (frozenset(DESTINATIONS), frozenset({"weights"})),
}
MIMIC_PATTERN = re.compile(r"^(mimic|chest_imagenome|imagenome|ms_cxr|mscxr)")
CHEXPERT_PATTERN = re.compile(r"^chexpert")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class CloudPolicyError(PermissionError):
    """A proposed upload falls outside CPE-CXR-1."""


@dataclass(frozen=True)
class UploadItem:
    dataset: str
    partition: str
    kind: str
    path: str
    sha256: str
    bytes: int

    @classmethod
    def from_mapping(cls, row: Mapping[str, Any]) -> UploadItem:
        try:
            return cls(dataset=str(row["dataset"]).strip().lower(), partition=str(row["partition"]).strip(),
                       kind=str(row["kind"]).strip(), path=str(row["path"]), sha256=str(row["sha256"]).strip().lower(),
                       bytes=int(row["bytes"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise CloudPolicyError(f"malformed upload manifest row {dict(row)!r}: {exc}") from exc


def check_item(item: UploadItem, destination: str) -> UploadItem:
    if MIMIC_PATTERN.match(item.dataset):
        raise CloudPolicyError(f"{item.path}: {item.dataset} is processed on the workstation only (PhysioNet DUA); "
                               "it never goes to any cloud")
    if CHEXPERT_PATTERN.match(item.dataset):
        raise CloudPolicyError(f"{item.path}: CheXpert images and their canvases stay on the workstation "
                               "(ADR-0004 decision 31); only the pretrained trunk weights may go to the private Modal workspace")
    if destination not in DESTINATIONS:
        raise CloudPolicyError(f"unknown destination {destination!r}; expected one of {DESTINATIONS}")
    key = (item.dataset, item.partition)
    if key not in POLICY:
        raise CloudPolicyError(f"{item.path}: {item.dataset}/{item.partition} is not in CPE-CXR-1 "
                               "(validation_gate, test, RSNA and MIMIC never leave the workstation)")
    destinations, kinds = POLICY[key]
    if destination not in destinations:
        raise CloudPolicyError(f"{item.path}: {item.dataset}/{item.partition} may go only to {sorted(destinations)}, "
                               f"not {destination}")
    if item.kind not in kinds:
        raise CloudPolicyError(f"{item.path}: artifact kind {item.kind!r} is not allowed for "
                               f"{item.dataset}/{item.partition} ({sorted(kinds)})")
    suffix = PurePath(item.path).suffix.lower()
    if suffix not in ALLOWED_KINDS[item.kind]:
        raise CloudPolicyError(f"{item.path}: a {item.kind} must be one of {ALLOWED_KINDS[item.kind]}, not {suffix!r}")
    if not _SHA256.match(item.sha256):
        raise CloudPolicyError(f"{item.path}: sha256 is not a lower-case SHA-256")
    if item.bytes < 0:
        raise CloudPolicyError(f"{item.path}: negative byte count")
    return item


def validate_upload_manifest(rows: Iterable[Mapping[str, Any] | UploadItem], destination: str) -> list[UploadItem]:
    """Validate every row of a proposed upload; refuses the whole manifest on the first violation."""

    items = [r if isinstance(r, UploadItem) else UploadItem.from_mapping(r) for r in rows]
    if not items:
        raise CloudPolicyError("an empty upload manifest is refused")
    paths = [i.path for i in items]
    if len(set(paths)) != len(paths):
        raise CloudPolicyError("duplicate paths in the upload manifest")
    return [check_item(i, destination) for i in items]


def require_local_file_matches(item: UploadItem) -> None:
    """Before an upload, the local file must exist and match the manifest's size and SHA-256."""

    from cxr_audit.provenance.hashing import sha256_file

    if not os.path.isfile(item.path):
        raise CloudPolicyError(f"{item.path}: file not found")
    if os.path.getsize(item.path) != item.bytes or sha256_file(item.path) != item.sha256:
        raise CloudPolicyError(f"{item.path}: size or SHA-256 differs from the upload manifest")
