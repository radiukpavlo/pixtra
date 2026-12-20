"""Patient-grouped deterministic allocations (SPEC 12.2; frozen pilot allocation rule).

Inputs are patient-level strata; outer-fold labels must come from the selected anchor.
This module never reads a data file or prints identifiers.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from hashlib import sha256
from typing import Any

from cxr_audit.data.split_policy import load_split_policy


class LeakageError(RuntimeError):
    """Patient assignments violate the partition firewall."""


def assert_patient_disjoint(assignment: Mapping[str, str], other: Mapping[str, str]) -> None:
    """Refuse shared patients assigned different partitions, without exposing their IDs."""
    conflicts = sum(assignment[p] != other[p] for p in assignment.keys() & other.keys())
    if conflicts:
        raise LeakageError(f"{conflicts} patient assignments cross partitions")


def _key(salt: str, patient: str) -> tuple[str, str]:
    if not isinstance(patient, str) or not patient or not isinstance(salt, str) or not salt:
        raise ValueError("Nonempty string identifiers and salt are required")
    return sha256((salt + patient).encode("utf-8")).hexdigest(), patient


def patient_stratum(labels: Sequence[int | None]) -> str:
    """Validation: any observed positive; all observed negatives; otherwise indeterminate."""
    if not labels or any(label is not None and label not in (0, 1) for label in labels):
        raise ValueError("Expected nonempty labels containing 0, 1 or None")
    if any(label == 1 for label in labels):
        return "positive"
    if all(label == 0 for label in labels):
        return "negative"
    return "indeterminate"


def _stratified(patients: Mapping[str, Any], salt: str) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = defaultdict(list)
    for patient, value in patients.items():
        if value in ("positive", "negative", "indeterminate"):
            stratum = value
        elif value is None or isinstance(value, (int, bool)) and value in (0, 1):
            stratum = patient_stratum([value])
        else:
            raise ValueError("Unknown patient stratum")
        _key(salt, patient)
        groups[stratum].append(patient)
    return {stratum: sorted(ids, key=lambda p: _key(salt, p)) for stratum, ids in groups.items()}


def assign_validation_subroles(patients: Mapping[str, str], salt: str | None = None) -> dict[str, str]:
    """Even SHA256 ranks select, odd ranks gate, independently within each stratum."""
    configured = load_split_policy().validation_salt
    if salt is not None and salt != configured:
        raise ValueError("Validation salt differs from the frozen split configuration")
    salt = configured
    if any(not isinstance(p, str) or not p.startswith("padchest_gr/") or p == "padchest_gr/" for p in patients):
        raise ValueError("Validation allocation requires namespaced PadChest patient identifiers")
    assigned = {}
    for ids in _stratified(patients, salt).values():
        for rank, patient in enumerate(ids):
            assigned[patient] = "validation_select" if rank % 2 == 0 else "validation_gate"
    return dict(sorted(assigned.items()))


def outer_folds(patients: Mapping[str, Any], n_folds: int = 5, salt: str = "pilot01-outer|") -> dict[str, int]:
    """Hash-ranked round-robin patient folds; pass one anchor label per patient.

    The default salt preserves pilot/configs/pilot01.yaml; the algorithm is ported,
    not imported. S01 must also compare to the saved v3 fold manifest before promotion.
    """
    if isinstance(n_folds, bool) or not isinstance(n_folds, int) or n_folds < 2:
        raise ValueError("At least two folds are required")
    assigned = {}
    for ids in _stratified(patients, salt).values():
        for rank, patient in enumerate(ids):
            assigned[patient] = rank % n_folds
    return dict(sorted(assigned.items()))


def select_anchors(studies: Mapping[str, Sequence[str]], salt: str | None = None) -> dict[str, str]:
    """One study per patient by SHA256(salt + patient + '|' + sample), then ID."""
    configured = load_split_policy().anchor_salt
    if salt is not None and salt != configured:
        raise ValueError("Anchor salt differs from the frozen split configuration")
    salt = configured
    anchors = {}
    seen: set[str] = set()
    for patient, samples in studies.items():
        _key(salt, patient)
        if not samples or len(set(samples)) != len(samples):
            raise ValueError("Missing or repeated study identifiers")
        if seen.intersection(samples):
            raise LeakageError("A study is linked to more than one patient")
        seen.update(samples)
        anchors[patient] = min(samples, key=lambda sample: _key(salt + patient + "|", sample))
    return dict(sorted(anchors.items()))


def anchor_rows(patients: Sequence[str], sample_ids: Sequence[str]):
    """Boolean row selector delegating to the sole SHA-256 anchor implementation."""
    import numpy as np

    if len(patients) != len(sample_ids):
        raise ValueError("Patient and sample identifiers must align")
    studies: dict[str, list[str]] = defaultdict(list)
    for patient, sample in zip(patients, sample_ids, strict=True):
        studies[patient].append(sample)
    anchors = select_anchors(studies)
    return np.asarray([anchors[p] == s for p, s in zip(patients, sample_ids, strict=True)], dtype=bool)
